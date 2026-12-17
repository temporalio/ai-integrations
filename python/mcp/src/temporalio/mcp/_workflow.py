"""Workflow-side durable MCP client."""

# pyright: reportUnusedClass=false

import dataclasses
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from mcp.shared.exceptions import MCPError
from mcp.types import (
    CallToolResult,
    GetPromptResult,
    ListPromptsResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    ReadResourceResult,
    RequestParamsMeta,
)

from temporalio import workflow
from temporalio.exceptions import ApplicationError
from temporalio.mcp._activity import (
    _activity_name,
    _CallToolRequest,
    _GetPromptRequest,
    _MCPRequest,
    _ReadResourceRequest,
)
from temporalio.mcp._nexus import (
    _nexus_operation_config_error,
    _registration_key,
)
from temporalio.workflow import ActivityConfig

if TYPE_CHECKING:
    from temporalio.nexusmcp.workflow import NexusMCPClient, NexusOperationConfig

# The default schedule-to-close timeout of list_tools. NexusMCPClient applies
# the same default only when neither schedule_to_close_timeout nor
# start_to_close_timeout is set.
_LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT = timedelta(minutes=1)


# The Nexus operation that lists tools. A tool cannot use this name.
_LIST_TOOLS_OPERATION = "list_tools"


class TemporalMCPClient:
    """A durable workflow proxy for an MCP Python SDK v2 client.

    This class is experimental and may change in future versions.

    Factory registrations execute as Activities with ``activity_config``; a one-minute
    ``start_to_close_timeout`` is added when the config sets neither
    ``start_to_close_timeout`` nor ``schedule_to_close_timeout``, and a
    10-second ``heartbeat_timeout`` when the config leaves it out. Set
    ``heartbeat_timeout`` to ``None`` or ``timedelta(0)`` to turn heartbeats
    off. Tool discovery is cached for the lifetime of this object by default.
    A non-None ``factory_argument`` selects a fresh worker-side client for every
    Activity. The argument is recorded in workflow history and must not contain
    secrets.

    A ``NexusService`` registration delegates tool discovery and calls directly
    to ``NexusMCPClient`` in the workflow. It supports the same tool-list cache,
    but refuses Activity options, factory arguments, request metadata, prompts
    and resources. Construct one client per workflow execution.

    Nexus operations use the ``nexus_operation_config`` of the ``NexusService``
    registration. The ``nexus_operation_config`` of this client overrides it
    key by key, and the ``nexus_operation_config`` of ``list_tools`` or
    ``call_tool`` overrides both for one call. A factory registration refuses
    ``nexus_operation_config``.

    This class intentionally does not inherit from ``mcp.Client`` or
    ``mcp.ClientSession``. It exposes the request/response operations that can
    cross a durable Activity boundary, while the real transport lifecycle stays
    on the worker.
    """

    def __init__(
        self,
        name: str,
        *,
        activity_config: ActivityConfig | None = None,
        cache_tools_list: bool = True,
        factory_argument: Any = None,
        nexus_operation_config: "NexusOperationConfig | None" = None,
    ) -> None:
        """Configure the registered name and MCP operation Activities."""
        self._name = name
        config = (
            ActivityConfig(**activity_config) if activity_config else ActivityConfig()
        )
        if (
            config.get("start_to_close_timeout") is None
            and config.get("schedule_to_close_timeout") is None
        ):
            config["start_to_close_timeout"] = timedelta(minutes=1)
        if "heartbeat_timeout" not in config:
            config["heartbeat_timeout"] = timedelta(seconds=10)
        self._activity_config: ActivityConfig = config
        self._cache_tools_list = cache_tools_list
        self._tools: ListToolsResult | None = None
        self._factory_argument = factory_argument
        self._explicit_activity_config = bool(activity_config)
        self._nexus_operation_config = nexus_operation_config
        self._nexus: NexusMCPClient | None = None
        self._nexus_config: NexusOperationConfig = {}

    def _nexus_client(self) -> "NexusMCPClient | None":
        if self._nexus is not None:
            return self._nexus
        registration = workflow.extern_functions().get(_registration_key(self._name))
        destination = registration() if registration else None
        if destination is None:
            return None
        if self._explicit_activity_config or self._factory_argument is not None:
            raise ApplicationError(
                f"Nexus MCP client {self._name!r} does not support activity_config "
                "or factory_argument",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )
        self._check_nexus_operation_config(self._nexus_operation_config)
        from temporalio.nexusmcp.workflow import NexusMCPClient, NexusOperationConfig

        # The client options override the registration options key by key.
        config = NexusOperationConfig(**(destination["nexus_operation_config"] or {}))
        config.update(self._nexus_operation_config or {})
        self._nexus_config = config
        self._nexus = NexusMCPClient(
            service=destination["service"],
            endpoint=destination["endpoint"],
            nexus_operation_config=config,
        )
        return self._nexus

    @property
    def name(self) -> str:
        """Return the registered MCP client name."""
        return self._name

    @property
    def cached_tools(self) -> ListToolsResult | None:
        """Return the cached tool result, or ``None`` when none is cached."""
        return self._tools

    def _request(self) -> _MCPRequest:
        return _MCPRequest(factory_argument=self._factory_argument)

    def _check_nexus_operation_config(
        self, config: "NexusOperationConfig | None"
    ) -> None:
        """Raise a non-retryable error if config has an unknown key or a bad value.

        NexusMCPClient raises ValueError for an unknown key, and the SDK or the
        server rejects a bad value. In workflow code, that fails the Workflow
        Task, and each retry fails the same way.
        """
        # Only None means no options. Another falsy value, such as [], is invalid.
        if config is None:
            return
        error = _nexus_operation_config_error(config)
        if error:
            raise ApplicationError(
                f"MCP client {self._name!r} got {error}",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )

    def _list_tools_config(
        self, call_config: "NexusOperationConfig | None"
    ) -> "NexusOperationConfig":
        """Return call_config with a schedule-to-close timeout for list_tools.

        list_tools is a synchronous operation, and start_to_close_timeout applies
        only to asynchronous operations. Without a schedule-to-close timeout, a
        configuration that sets only start_to_close_timeout leaves list_tools
        without a deadline.
        """
        from temporalio.nexusmcp.workflow import NexusOperationConfig

        config = NexusOperationConfig(**(call_config or {}))
        timeout = config.get(
            "schedule_to_close_timeout",
            self._nexus_config.get("schedule_to_close_timeout"),
        )
        # Temporal treats a zero timeout as unset.
        if not timeout:
            config["schedule_to_close_timeout"] = _LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT
        return config

    def _reject_nexus_operation_config(
        self, call_config: "NexusOperationConfig | None"
    ) -> None:
        """Raise if a factory registration gets Nexus operation options.

        None and an empty dict mean no options. Any other value is rejected,
        also a falsy one such as [] or False.
        """
        if any(
            config is not None and config != {}
            for config in (self._nexus_operation_config, call_config)
        ):
            raise ApplicationError(
                f"MCP client {self._name!r} is not a Nexus registration and does "
                "not support nexus_operation_config",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )

    async def _execute(
        self, operation: str, request: _MCPRequest, result_type: Any
    ) -> Any:
        if self._nexus_client() is not None:
            raise ApplicationError(
                f"Nexus MCP clients do not support {operation}; only tools are supported",
                type="MCPUnsupportedOperation",
                non_retryable=True,
            )
        self._reject_nexus_operation_config(None)
        return await workflow.execute_activity(
            _activity_name(self._name, operation),
            dataclasses.asdict(request),
            result_type=result_type,
            **self._activity_config,
        )

    async def list_tools(
        self, *, nexus_operation_config: "NexusOperationConfig | None" = None
    ) -> ListToolsResult:
        """List tools through the registered transport, caching when configured.

        A factory registration follows every pagination cursor in one
        Activity. A Nexus registration reads one ``list_tools`` response.
        ``nexus_operation_config`` applies to this call only. A cached result
        starts no operation, so the options have no effect.
        """
        # Check the options before the cache, so the result does not depend on
        # whether the tool list is cached.
        nexus = self._nexus_client()
        if nexus is not None:
            self._check_nexus_operation_config(nexus_operation_config)
        else:
            self._reject_nexus_operation_config(nexus_operation_config)
        if self._cache_tools_list and self._tools is not None:
            return self._tools
        if nexus is not None:
            tools = ListToolsResult(
                tools=await nexus.list_tools(
                    nexus_operation_config=self._list_tools_config(
                        nexus_operation_config
                    )
                )
            )
            # NexusMCPClient refuses to call the operation that lists tools, so
            # a tool with that name cannot be called. Fail at discovery, before
            # a caller can pick it.
            if any(tool.name == _LIST_TOOLS_OPERATION for tool in tools.tools):
                raise ApplicationError(
                    f"Nexus MCP client {self._name!r} got a tool named "
                    f"{_LIST_TOOLS_OPERATION!r}, which is reserved for the "
                    "operation that lists tools",
                    type="MCPError",
                    non_retryable=True,
                )
        else:
            value = await self._execute("list-tools", self._request(), dict[str, Any])
            tools = ListToolsResult.model_validate(value)
        if self._cache_tools_list:
            self._tools = tools
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        meta: RequestParamsMeta | None = None,
        nexus_operation_config: "NexusOperationConfig | None" = None,
    ) -> CallToolResult:
        """Call a tool.

        ``meta`` is the only request metadata carried by this client, because
        ``call_tool`` is the only operation with a caller that supplies it.
        ``nexus_operation_config`` applies to this call only.
        """
        nexus = self._nexus_client()
        if nexus is not None:
            if meta is not None:
                raise ApplicationError(
                    "Nexus MCP clients do not support request metadata",
                    type="MCPUnsupportedOption",
                    non_retryable=True,
                )
            self._check_nexus_operation_config(nexus_operation_config)
            try:
                return await nexus.call_tool(
                    name, arguments, nexus_operation_config=nexus_operation_config
                )
            except MCPError as error:
                # NexusMCPClient raises MCPError for an empty or reserved tool
                # name. In workflow code, that fails the Workflow Task, and each
                # retry fails the same way.
                raise ApplicationError(
                    str(error), type="MCPError", non_retryable=True
                ) from error
        self._reject_nexus_operation_config(nexus_operation_config)
        request = _CallToolRequest(
            factory_argument=self._factory_argument,
            meta=meta,
            name=name,
            arguments=arguments,
        )
        value = await self._execute("call-tool", request, dict[str, Any])
        return CallToolResult.model_validate(value)

    async def list_prompts(self) -> ListPromptsResult:
        """List all prompts in one Activity, following every pagination cursor."""
        value = await self._execute("list-prompts", self._request(), dict[str, Any])
        return ListPromptsResult.model_validate(value)

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> GetPromptResult:
        """Get a prompt."""
        request = _GetPromptRequest(
            factory_argument=self._factory_argument,
            name=name,
            arguments=arguments,
        )
        value = await self._execute("get-prompt", request, dict[str, Any])
        return GetPromptResult.model_validate(value)

    async def list_resources(self) -> ListResourcesResult:
        """List all resources in one Activity, following every pagination cursor."""
        value = await self._execute("list-resources", self._request(), dict[str, Any])
        return ListResourcesResult.model_validate(value)

    async def list_resource_templates(self) -> ListResourceTemplatesResult:
        """List all resource templates, following every pagination cursor."""
        value = await self._execute(
            "list-resource-templates",
            self._request(),
            dict[str, Any],
        )
        return ListResourceTemplatesResult.model_validate(value)

    async def read_resource(self, uri: str) -> ReadResourceResult:
        """Read a resource."""
        request = _ReadResourceRequest(
            factory_argument=self._factory_argument,
            uri=uri,
        )
        value = await self._execute("read-resource", request, dict[str, Any])
        return ReadResourceResult.model_validate(value)
