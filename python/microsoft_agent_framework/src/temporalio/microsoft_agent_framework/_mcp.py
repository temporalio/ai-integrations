"""MCP tools for an agent, listed and called through ``temporalio-mcp`` Activities."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from agent_framework import (
    AgentSession,
    Content,
    ContextProvider,
    FunctionTool,
    SessionContext,
)
from agent_framework.exceptions import ToolExecutionException

from temporalio import workflow
from temporalio.common import Priority, RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.microsoft_agent_framework.workflow import (
    ApprovalMode,
    MicrosoftAgentFrameworkWorkflowError,
    _propagate_workflow_cancellation,
)
from temporalio.workflow import (
    ActivityCancellationType,
    ActivityConfig,
    VersioningIntent,
)

if TYPE_CHECKING:
    from mcp.types import CallToolResult, Tool

    from temporalio.mcp import TemporalMCPClient


class _Unset:
    """The type of ``_UNSET``: an option the caller did not give."""


_UNSET = _Unset()


class TemporalMCPToolProvider(ContextProvider):
    """Gives an agent the tools of an MCP server registered on the worker.

    Pass it as ``Agent(context_providers=[TemporalMCPToolProvider("github")])``.
    ``server`` names an ``mcp.Client`` factory registered with
    ``MicrosoftAgentFrameworkPlugin(mcp_clients=...)``; the factory, transport and
    credentials stay on the worker. Before each run the provider lists the
    server's tools with the ``temporalio.mcp.{server}.list-tools`` Activity and
    contributes one ``FunctionTool`` per tool, with the server's full input
    schema, whose call runs the ``temporalio.mcp.{server}.call-tool`` Activity.
    Agent Framework's own loop decides when to call them, so middleware and
    approvals apply as they do to any tool. A workflow cancelled during a call
    stops: the cancelled Activity reaches the tool as ``asyncio.CancelledError``,
    as with ``activity_as_tool``.

    ``cache_tools=False`` (the default) lists on every run, so a server
    restarted with different tools is picked up; ``True`` lists once per
    provider instance. ``tool_name_prefix``, ``allowed_tools``,
    ``approval_mode`` and ``parse_tool_results`` work as on the framework's
    ``MCPTool``. Tool names are normalized the same way: a character outside
    ``A-Za-z0-9_.-`` becomes ``-`` and the separators between the prefix and
    the name are trimmed, so ``files/read`` reaches the model as ``files-read``
    and prefix ``gh_`` gives ``gh_files-read``. ``allowed_tools`` matches the
    server's own names, ``approval_mode`` is one mode for every tool of the
    server (the per-tool mapping ``MCPTool`` also takes is rejected), and
    ``parse_tool_results`` replaces the default mapping of a ``CallToolResult``
    to content. Server prompts are not loaded, a result's ``_meta`` is not
    carried, and there is no ``tool_result_content`` choice.

    When the worker registers the server as a ``temporalio.mcp.NexusService``,
    the provider lists and calls its tools as Nexus operations from the
    workflow, with no Activity. The Nexus operation options come from the
    ``NexusService``. The activity options below are refused there with a
    non-retryable ``ApplicationError`` of type ``MCPUnsupportedOption`` before
    any operation starts.

    The activity options apply to every MCP Activity of this provider;
    ``summary`` defaults to the server name. Without ``start_to_close_timeout``
    or ``schedule_to_close_timeout`` the ``temporalio-mcp`` default of one
    minute applies. ``heartbeat_timeout`` left unset means ``temporalio-mcp``'s
    default of 10 seconds: the MCP Activities heartbeat at half the heartbeat
    timeout while they run, which is how a cancel reaches a request already
    running on a worker and how a lost worker is noticed before the
    start-to-close timeout. Pass a ``timedelta`` to change it, or ``None`` to
    turn heartbeats off.
    """

    def __init__(
        self,
        server: str,
        *,
        cache_tools: bool = False,
        tool_name_prefix: str | None = None,
        allowed_tools: Collection[str] | None = None,
        approval_mode: ApprovalMode | None = None,
        parse_tool_results: Callable[[CallToolResult], str | list[Content]]
        | None = None,
        task_queue: str | None = None,
        schedule_to_close_timeout: timedelta | None = None,
        schedule_to_start_timeout: timedelta | None = None,
        start_to_close_timeout: timedelta | None = None,
        heartbeat_timeout: timedelta | None | _Unset = _UNSET,
        retry_policy: RetryPolicy | None = None,
        cancellation_type: ActivityCancellationType | _Unset = _UNSET,
        versioning_intent: VersioningIntent | None = None,
        summary: str | None = None,
        priority: Priority | _Unset = _UNSET,
    ) -> None:
        """Configure the server name, tool naming and filtering, and activity options.

        Raises:
            RuntimeError: If the ``mcp`` extra is not installed.
            MicrosoftAgentFrameworkWorkflowError: If ``approval_mode`` is not
                ``"always_require"``, ``"never_require"`` or ``None``.
        """
        try:
            from temporalio.mcp import TemporalMCPClient
        except ImportError as err:
            raise RuntimeError(
                "TemporalMCPToolProvider requires the 'mcp' extra and MCP Python SDK v2; "
                "install temporalio-microsoft-agent-framework[mcp]"
            ) from err
        # Checked through Any: the annotation is a Literal, but MCPTool also
        # takes a per-tool mapping here, which FunctionTool would keep as is
        # with no tool asking for approval, so a dict is refused at runtime.
        given_mode: Any = approval_mode
        if given_mode is not None and given_mode not in (
            "always_require",
            "never_require",
        ):
            raise MicrosoftAgentFrameworkWorkflowError(
                f"TemporalMCPToolProvider({server!r}) got approval_mode="
                f"{approval_mode!r}; it takes 'always_require' or 'never_require' "
                "for every tool of the server. For per-tool approval, split the "
                "tools over two providers with different tool_name_prefix and "
                "allowed_tools."
            )
        # Two providers of one server need different prefixes anyway, or their
        # tool names collide; the prefix keeps their provider state apart too.
        source_id = f"temporal_mcp:{server}"
        if tool_name_prefix:
            source_id += f":{tool_name_prefix}"
        super().__init__(source_id)
        self._server = server
        self._cache_tools = cache_tools
        self._prefix = tool_name_prefix
        self._allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self._approval_mode: ApprovalMode | None = approval_mode
        self._parse_tool_results = parse_tool_results
        self._tools: list[FunctionTool] | None = None
        activity_config = ActivityConfig(
            task_queue=task_queue,
            schedule_to_close_timeout=schedule_to_close_timeout,
            schedule_to_start_timeout=schedule_to_start_timeout,
            start_to_close_timeout=start_to_close_timeout,
            retry_policy=retry_policy,
            cancellation_type=ActivityCancellationType.TRY_CANCEL
            if isinstance(cancellation_type, _Unset)
            else cancellation_type,
            versioning_intent=versioning_intent,
            summary=summary if summary is not None else server,
            priority=Priority.default if isinstance(priority, _Unset) else priority,
        )
        if not isinstance(heartbeat_timeout, _Unset):
            # temporalio-mcp applies its 10-second default when the key is
            # absent and keeps an explicit None, which turns heartbeats off, so
            # the key is set only when the caller chose a value.
            activity_config["heartbeat_timeout"] = heartbeat_timeout
        self._activity_config = activity_config
        # The activity options the caller set. A Nexus registration runs no
        # Activity, so it refuses them instead of ignoring them. None is the
        # default of the first group; heartbeat_timeout=None turns heartbeats
        # off, so the second group uses _UNSET.
        self._given_activity_options = [
            name
            for name, value in (
                ("task_queue", task_queue),
                ("schedule_to_close_timeout", schedule_to_close_timeout),
                ("schedule_to_start_timeout", schedule_to_start_timeout),
                ("start_to_close_timeout", start_to_close_timeout),
                ("retry_policy", retry_policy),
                ("versioning_intent", versioning_intent),
                ("summary", summary),
            )
            if value is not None
        ] + [
            name
            for name, value in (
                ("heartbeat_timeout", heartbeat_timeout),
                ("cancellation_type", cancellation_type),
                ("priority", priority),
            )
            if not isinstance(value, _Unset)
        ]
        # Built on first use in the workflow, where the worker's registration
        # tells an Activity route from a Nexus route.
        self._mcp_client_type = TemporalMCPClient
        self._mcp_client: TemporalMCPClient | None = None

    @property
    def _client(self) -> TemporalMCPClient:
        if self._mcp_client is not None:
            return self._mcp_client
        if _uses_nexus(self._server):
            if self._given_activity_options:
                raise ApplicationError(
                    f"TemporalMCPToolProvider({self._server!r}) got "
                    f"{', '.join(self._given_activity_options)}, but the worker "
                    "registers the server as a NexusService, which runs no Activity. "
                    "Set Nexus operation options on the NexusService instead.",
                    type="MCPUnsupportedOption",
                    non_retryable=True,
                )
            client = self._mcp_client_type(self._server, cache_tools_list=False)
        else:
            client = self._mcp_client_type(
                self._server,
                activity_config=self._activity_config,
                # This provider decides when to list; the durable client never caches.
                cache_tools_list=False,
            )
        self._mcp_client = client
        return client

    @property
    def server(self) -> str:
        """The MCP server name registered on the worker."""
        return self._server

    async def before_run(
        self,
        *,
        agent: Any,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
    ) -> None:
        """List the server's tools and add them to this run.

        Tools passed to ``agent.run(tools=...)`` are merged after context
        providers run, so a collision with one of those raises the framework's
        own ``ValueError`` instead and fails the workflow task.

        Raises:
            MicrosoftAgentFrameworkWorkflowError: If a listed tool has the name of a
                tool the agent already has, from its own ``tools`` or from
                another provider, or the server lists one name twice.
        """
        tools = await self._load_tools()
        self._check_names(agent, context, tools)
        context.extend_tools(self.source_id, tools)

    async def _load_tools(self) -> list[FunctionTool]:
        if self._cache_tools and self._tools is not None:
            return self._tools
        listed = await self._client.list_tools()
        tools = [
            self._function_tool(tool)
            for tool in listed.tools
            if self._allowed_tools is None or tool.name in self._allowed_tools
        ]
        if self._cache_tools:
            self._tools = tools
        return tools

    def _function_tool(self, tool: Tool) -> FunctionTool:
        server_tool_name = tool.name
        name = _exposed_name(_normalize_name(server_tool_name), self._prefix)

        async def call(**arguments: Any) -> str | list[Content]:
            with _propagate_workflow_cancellation():
                result = await self._client.call_tool(server_tool_name, arguments)
            return self._parse(result)

        return FunctionTool(
            name=name,
            description=tool.description or "",
            func=call,
            input_model=dict(tool.input_schema),
            approval_mode=self._approval_mode,
        )

    def _parse(self, result: CallToolResult) -> str | list[Content]:
        parsed = (
            self._parse_tool_results(result)
            if self._parse_tool_results is not None
            else _contents(result)
        )
        if result.is_error:
            # The framework's MCPTool raises the same way, so the loop records
            # a tool error for the model instead of a successful result.
            text = (
                "\n".join(c.text for c in parsed if c.type == "text" and c.text)
                if isinstance(parsed, list)
                else str(parsed)
            )
            raise ToolExecutionException(
                f"MCP tool returned an error: {text or parsed!s}"
            )
        return parsed

    def _check_names(
        self, agent: Any, context: SessionContext, tools: list[FunctionTool]
    ) -> None:
        taken: dict[str, str] = {}
        default_options = getattr(agent, "default_options", None)
        agent_tools = (
            default_options.get("tools") if isinstance(default_options, dict) else None
        )
        for name in _tool_names(agent_tools or []):
            taken[name] = "the agent's own tools"
        for name in _tool_names(context.tools):
            taken.setdefault(name, "another context provider")
        for tool in tools:
            source = taken.get(tool.name)
            if source is not None:
                raise MicrosoftAgentFrameworkWorkflowError(
                    f"MCP server {self._server!r} lists a tool named {tool.name!r}, which the "
                    f"agent already has from {source}. Set tool_name_prefix or allowed_tools "
                    "on TemporalMCPToolProvider."
                )
            taken[tool.name] = f"MCP server {self._server!r}"


_NAME_OUTSIDE_SAFE_SET = re.compile(r"[^A-Za-z0-9_.-]")
_NAME_SEPARATORS = "_.-"


def _uses_nexus(server: str) -> bool:
    """Return whether the worker registers ``server`` as a ``NexusService``."""
    try:
        from temporalio.mcp._nexus import _registration_key
    except ImportError:
        # A temporalio-mcp release without NexusService.
        return False
    registration = workflow.extern_functions().get(_registration_key(server))
    return registration is not None and registration() is not None


def _normalize_name(name: str) -> str:
    """Replace the characters providers reject in a tool name, as ``MCPTool`` does."""
    return _NAME_OUTSIDE_SAFE_SET.sub("-", name)


def _exposed_name(normalized: str, prefix: str | None) -> str:
    """Join the prefix and the normalized name the way ``MCPTool`` does."""
    if not prefix:
        return normalized
    normalized_prefix = _normalize_name(prefix).rstrip(_NAME_SEPARATORS)
    if not normalized_prefix:
        return normalized
    trimmed = normalized.lstrip(_NAME_SEPARATORS)
    return f"{normalized_prefix}_{trimmed}" if trimmed else normalized_prefix


def _tool_names(tools: Any) -> list[str]:
    names: list[str] = []
    for tool in tools:
        name = getattr(tool, "name", None)
        if isinstance(name, str):
            names.append(name)
    return names


def _contents(result: CallToolResult) -> list[Content]:
    """Map a ``CallToolResult`` to content the way the framework's ``MCPTool`` does.

    Structured content wins when the server returns it; otherwise text, image,
    audio, resource links and embedded resources map to their content types.
    """
    from mcp import types

    if result.structured_content is not None:
        return [Content.from_text(json.dumps(result.structured_content, default=str))]
    contents: list[Content] = []
    for item in result.content:
        if isinstance(item, types.TextContent):
            contents.append(Content.from_text(item.text))
        elif isinstance(item, (types.ImageContent, types.AudioContent)):
            contents.append(
                Content.from_uri(
                    uri=f"data:{item.mime_type};base64,{item.data}",
                    media_type=item.mime_type,
                )
            )
        elif isinstance(item, types.ResourceLink):
            contents.append(
                Content.from_uri(uri=str(item.uri), media_type=item.mime_type)
            )
        elif isinstance(item, types.EmbeddedResource):
            resource = item.resource
            if isinstance(resource, types.TextResourceContents):
                contents.append(Content.from_text(resource.text))
            else:
                mime = resource.mime_type or "application/octet-stream"
                blob = resource.blob
                if not blob.startswith("data:"):
                    blob = f"data:{mime};base64,{blob}"
                contents.append(Content.from_uri(uri=blob, media_type=mime))
        else:
            contents.append(Content.from_text(str(item)))
    if not contents:
        contents.append(Content.from_text("null"))
    return contents
