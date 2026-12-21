"""ADK toolset for MCP tools served by a Nexus service."""

from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from typing import Any, cast

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.auth.auth_credential import AuthCredential
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset, ToolPredicate
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
from google.adk.tools.mcp_tool.mcp_tool import McpTool, _dump_mcp_model
from google.adk.tools.tool_context import ToolContext
from mcp import types

from temporalio import workflow
from temporalio.exceptions import ApplicationError
from temporalio.nexusmcp.workflow import NexusMCPClient, NexusOperationConfig

# The Nexus operation that lists tools. A tool cannot use this name.
_LIST_TOOLS_OPERATION = "list_tools"

# NexusMCPClient adds the same default when neither schedule_to_close_timeout
# nor start_to_close_timeout is set.
_DEFAULT_SCHEDULE_TO_CLOSE_TIMEOUT = timedelta(minutes=1)

_TIMEOUT_KEYS = (
    "schedule_to_close_timeout",
    "schedule_to_start_timeout",
    "start_to_close_timeout",
)


def _unsupported(message: str) -> ApplicationError:
    # In workflow code, any other exception fails the Workflow Task, and each
    # retry fails the same way.
    return ApplicationError(message, type="MCPUnsupportedOption", non_retryable=True)


def _config_error(config: Any) -> str | None:
    """Return why config is not a valid NexusOperationConfig, or None.

    The SDK checks the values only when it schedules the operation, and the
    server rejects a negative timeout in the schedule command.
    """
    if not isinstance(config, Mapping):
        return "nexus_operation_config must be a dict"
    # str() makes keys of mixed types sortable.
    unknown = sorted(
        str(key) for key in set(config) - NexusOperationConfig.__optional_keys__
    )
    if unknown:
        return "unknown Nexus operation config keys: " + ", ".join(unknown)
    for key in _TIMEOUT_KEYS:
        value = config.get(key)
        if value is not None and (
            not isinstance(value, timedelta) or value < timedelta(0)
        ):
            return f"{key} must be a timedelta that is not negative, or None"
    summary = config.get("summary")
    if summary is not None and not isinstance(summary, str):
        return "summary must be a str or None"
    if "cancellation_type" in config and not isinstance(
        config["cancellation_type"], workflow.NexusOperationCancellationType
    ):
        return "cancellation_type must be a NexusOperationCancellationType"
    event_groups = config.get("event_groups")
    if event_groups is not None and (
        isinstance(event_groups, (str, bytes))
        or not isinstance(event_groups, Sequence)
        or not all(isinstance(group, workflow.EventGroup) for group in event_groups)
    ):
        return (
            "event_groups must be a sequence of event groups from "
            "workflow.create_event_group(), or None"
        )
    return None


def _with_default_timeout(
    config: NexusOperationConfig, *, sync: bool
) -> NexusOperationConfig:
    """Return config with the default schedule-to-close timeout when it has no deadline.

    Temporal treats a zero timeout as unset. start_to_close_timeout bounds only
    asynchronous operations, so it is not a deadline for a sync operation.
    """
    config = NexusOperationConfig(**config)
    deadline = config.get("schedule_to_close_timeout") or (
        not sync and config.get("start_to_close_timeout")
    )
    if not deadline:
        config["schedule_to_close_timeout"] = _DEFAULT_SCHEDULE_TO_CLOSE_TIMEOUT
    return config


class _NexusMcpTool(McpTool):
    """ADK McpTool that calls its tool as a Nexus operation.

    McpTool builds the declarations, applies require_confirmation and formats
    the result. Only the MCP request runs through NexusMCPClient.
    """

    def __init__(
        self,
        *,
        mcp_tool: types.Tool,
        client: NexusMCPClient,
        config: NexusOperationConfig,
        require_confirmation: bool | Callable[..., bool],
    ) -> None:
        super().__init__(
            mcp_tool=mcp_tool,
            # McpTool only stores the session manager. _run_async_impl below
            # does not use it.
            mcp_session_manager=cast(MCPSessionManager, cast(object, None)),
            require_confirmation=require_confirmation,
        )
        self._client = client
        self._config = config

    async def _run_async_impl(
        self,
        *,
        args: dict[str, Any],
        tool_context: ToolContext,
        credential: AuthCredential,
    ) -> dict[str, Any]:
        # tool_name_prefix renames the ADK tool, not the operation.
        result = await self._client.call_tool(
            self.raw_mcp_tool.name,
            args,
            nexus_operation_config=_with_default_timeout(self._config, sync=False),
        )
        # The same result format as McpTool on MCP Python SDK v2, which the
        # connector requires.
        dumped = _dump_mcp_model(result)
        dumped.pop("resultType", None)
        return dumped


class TemporalNexusMcpToolSet(BaseToolset):
    """ADK toolset for MCP tools served by a Nexus service.

    The service has a ``list_tools`` operation and one operation per tool,
    as built with ``temporalio.nexusmcp``. ``get_tools`` and each tool call
    run as Nexus operations in the workflow, through ``NexusMCPClient``. No
    worker registration is needed.

    Each ``get_tools`` call is one ``list_tools`` operation. ADK lists a
    toolset's tools once per invocation.
    """

    def __init__(
        self,
        *,
        service: str,
        endpoint: str,
        nexus_operation_config: NexusOperationConfig | None = None,
        tool_filter: ToolPredicate | list[str] | None = None,
        tool_name_prefix: str | None = None,
        require_confirmation: bool | Callable[..., bool] = False,
        not_in_workflow_toolset: Callable[[Any | None], McpToolset] | None = None,
    ) -> None:
        """Initializes the toolset.

        Args:
            service: Nexus service name.
            endpoint: Nexus endpoint name.
            nexus_operation_config: Options for every Nexus operation of this
                toolset. If it sets neither ``schedule_to_close_timeout`` nor
                ``start_to_close_timeout``, each operation gets a one-minute
                ``schedule_to_close_timeout``. ``list_tools`` is synchronous,
                so it gets that default unless ``schedule_to_close_timeout``
                is set. A zero timeout counts as unset.
            tool_filter: Tool names or a predicate that selects tools, as in
                ``McpToolset``.
            tool_name_prefix: Prefix for the tool names, as in ``McpToolset``.
            require_confirmation: Whether a tool call needs confirmation, as
                in ``McpToolset``.
            not_in_workflow_toolset: Optional factory that returns the
                ``McpToolset`` to use outside ``workflow.in_workflow()``, such
                as in local ADK runs. ``get_tools()`` raises ``ValueError``
                outside a workflow if it is omitted.

        Raises:
            ApplicationError: Non-retryable, of type ``MCPUnsupportedOption``,
                if service or endpoint is empty or ``nexus_operation_config``
                has an unknown key or a bad value.
        """
        super().__init__(tool_filter=tool_filter, tool_name_prefix=tool_name_prefix)
        if (
            not isinstance(service, str)
            or not isinstance(endpoint, str)
            or not service.strip()
            or not endpoint.strip()
        ):
            raise _unsupported("Nexus MCP toolset needs a service and an endpoint")
        # Only None means no options. Another falsy value, such as [], is invalid.
        if nexus_operation_config is not None:
            error = _config_error(nexus_operation_config)
            if error:
                raise _unsupported(f"Nexus MCP toolset {service!r} got {error}")
        self._service = service
        self._endpoint = endpoint
        # Copy the options, so a later change to the caller's dict does not
        # change the toolset.
        self._config = NexusOperationConfig(**(nexus_operation_config or {}))
        self._require_confirmation = require_confirmation
        self._not_in_workflow_toolset = not_in_workflow_toolset

    async def get_tools(
        self, readonly_context: ReadonlyContext | None = None
    ) -> list[BaseTool]:
        """Lists the tools of the Nexus service.

        Raises:
            ApplicationError: Non-retryable, if the service returns an invalid
                tool list or a tool named ``list_tools``, or if a selected tool
                names an MCP Apps UI resource. ADK logs a listing
                error and runs the agent without this toolset's tools.
        """
        if not workflow.in_workflow():
            if self._not_in_workflow_toolset is None:
                raise ValueError(
                    "Attempted to use TemporalNexusMcpToolSet outside a workflow, "
                    "but no not_in_workflow_toolset was provided."
                )
            return await self._not_in_workflow_toolset(None).get_tools(readonly_context)

        # One client per listing, so a toolset shared by several workflows
        # shares no client.
        client = NexusMCPClient(
            service=self._service,
            endpoint=self._endpoint,
            nexus_operation_config=self._config,
        )
        mcp_tools = await client.list_tools(
            nexus_operation_config=_with_default_timeout(self._config, sync=True)
        )
        # NexusMCPClient refuses to call the operation that lists tools, so a
        # tool with that name cannot be called.
        if any(tool.name == _LIST_TOOLS_OPERATION for tool in mcp_tools):
            raise ApplicationError(
                f"Nexus MCP toolset {self._service!r} got a tool named "
                f"{_LIST_TOOLS_OPERATION!r}, which is reserved for the operation "
                "that lists tools",
                type="MCPError",
                non_retryable=True,
            )
        tools: list[_NexusMcpTool] = []
        for mcp_tool in mcp_tools:
            try:
                tool = _NexusMcpTool(
                    mcp_tool=mcp_tool,
                    client=client,
                    config=self._config,
                    require_confirmation=self._require_confirmation,
                )
            except ValueError as error:
                # McpTool refuses tool names that ADK reserves. McpToolset
                # skips such a tool and keeps the others.
                workflow.logger.warning("Skipping MCP tool: %s", error)
                continue
            if self._is_tool_selected(tool, readonly_context):
                tools.append(tool)
        # McpTool renders an MCP Apps widget for a tool with a ui:// resource,
        # and the widget reads that resource from the MCP server. Nexus MCP
        # servers serve no resources. Fail at discovery, before the model can
        # pick such a tool.
        ui_tools = sorted(tool.name for tool in tools if tool.mcp_app_resource_uri)
        if ui_tools:
            raise _unsupported(
                f"Nexus MCP toolset {self._service!r} lists tools {ui_tools} with "
                "an MCP Apps UI resource in _meta. Nexus MCP servers do not serve "
                "resources. Remove the resource from these tools or exclude them "
                "with tool_filter."
            )
        # McpToolset sorts by name for a stable order across turns.
        tools.sort(key=lambda tool: tool.name)
        return list[BaseTool](tools)
