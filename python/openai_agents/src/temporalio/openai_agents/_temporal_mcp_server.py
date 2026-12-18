"""Adapter exposing durable MCP v2 clients as OpenAI Agents MCP servers."""

# pyright: reportUnusedClass=false

from __future__ import annotations

import asyncio
import inspect
from typing import Any, cast

from agents import AgentBase, RunContextWrapper
from agents.mcp import MCPServer
from agents.mcp.util import ToolFilter, ToolFilterContext
from mcp.types import (
    CallToolResult,
    GetPromptResult,
    ListPromptsResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ReadResourceResult,
    RequestParamsMeta,
    Tool,
)

from temporalio import workflow
from temporalio.exceptions import (
    ApplicationError,
    CancelledError,
    NexusOperationError,
)
from temporalio.mcp import TemporalMCPClient
from temporalio.mcp._nexus import _registration_key
from temporalio.openai_agents._openai_runner import _track_tool_operation

_NEXUS_TOOL_WAIT_PATCH = "temporalio.openai_agents.nexus-mcp-tool-wait"
"""Patch ID that gates waiting for a stopped run's Nexus MCP tool calls.

Runs that called a Nexus MCP tool before the patch replay without the wait.
"""


class _TemporalMCPServer(MCPServer):
    def __init__(
        self,
        client: TemporalMCPClient,
        *,
        tool_filter: ToolFilter = None,
        **kwargs: Any,
    ) -> None:
        self._client = client
        self._tool_filter = tool_filter
        super().__init__(**kwargs)

    @property
    def name(self) -> str:
        return self._client.name

    async def connect(self) -> None:
        pass

    async def cleanup(self) -> None:
        pass

    async def list_tools(
        self,
        run_context: RunContextWrapper[Any] | None = None,
        agent: AgentBase | None = None,
    ) -> list[Tool]:
        # The Agents SDK sends a tool's _meta and the tool_meta_resolver result as
        # request metadata on every call, and the Nexus route rejects request
        # metadata. Fail at discovery, before the model can pick a tool that
        # cannot be called. Check the resolver first, so the error does not
        # depend on the list_tools operation.
        if self.tool_meta_resolver is not None and self._uses_nexus():
            raise ApplicationError(
                f"Nexus MCP server {self.name!r} does not support tool_meta_resolver. "
                "Nexus MCP clients do not support request metadata.",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )
        tools = (await self._client.list_tools()).tools
        return self._check_nexus_tools(
            await self._filter_tools(tools, run_context, agent)
        )

    def _check_nexus_tools(self, tools: list[Tool]) -> list[Tool]:
        if not self._uses_nexus():
            return tools
        # The Agents SDK forwards an empty _meta too, so check for None.
        names = [tool.name for tool in tools if tool.meta is not None]
        if names:
            raise ApplicationError(
                f"Nexus MCP server {self.name!r} advertises _meta on tools "
                f"{names}. The Agents SDK sends tool _meta with every call, and "
                "Nexus MCP clients do not support request metadata. Remove _meta "
                "from these tools or exclude them with tool_filter.",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )
        return tools

    async def _filter_tools(
        self,
        tools: list[Tool],
        run_context: RunContextWrapper[Any] | None,
        agent: AgentBase | None,
    ) -> list[Tool]:
        if self._tool_filter is None:
            return tools
        if isinstance(self._tool_filter, dict):
            return self._apply_static_tool_filter(tools)
        if run_context is None or agent is None:
            raise ValueError(
                "run_context and agent are required for dynamic MCP tool filtering"
            )
        context = ToolFilterContext(
            run_context=run_context, agent=agent, server_name=self.name
        )
        filtered: list[Tool] = []
        for tool in tools:
            included = self._tool_filter(context, tool)
            if inspect.isawaitable(included):
                included = await included
            if included:
                filtered.append(tool)
        return filtered

    def _apply_static_tool_filter(self, tools: list[Tool]) -> list[Tool]:
        assert isinstance(self._tool_filter, dict)
        if "allowed_tool_names" in self._tool_filter:
            allowed = self._tool_filter["allowed_tool_names"]
            tools = [tool for tool in tools if tool.name in allowed]
        if "blocked_tool_names" in self._tool_filter:
            blocked = self._tool_filter["blocked_tool_names"]
            tools = [tool for tool in tools if tool.name not in blocked]
        return tools

    @property
    def cached_tools(self) -> list[Tool] | None:
        result = self._client.cached_tools
        if result is None:
            return None
        if isinstance(self._tool_filter, dict):
            return self._apply_static_tool_filter(result.tools)
        # A callable filter depends on the current run context and agent, neither
        # of which is available to this context-free property.
        if self._tool_filter is not None:
            return None
        return result.tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        request_meta = cast(RequestParamsMeta | None, meta)
        if not self._uses_nexus() or not workflow.patched(_NEXUS_TOOL_WAIT_PATCH):
            return await self._client.call_tool(tool_name, arguments, meta=request_meta)
        # The Agents SDK cancels a stopped run's tool tasks without waiting.
        # Tracking makes the runner wait for the Nexus operation, so it keeps its
        # cancellation type, as with nexus_operation_as_tool.
        with _track_tool_operation() as tracked:
            try:
                return await self._client.call_tool(
                    tool_name, arguments, meta=request_meta
                )
            except NexusOperationError as e:
                # The run stopped and the Agents SDK cancelled this call. End it
                # as cancelled, so asyncio and the Agents SDK do not log its error.
                if tracked.cancelled and isinstance(e.cause, CancelledError):
                    raise asyncio.CancelledError() from e
                raise

    def _uses_nexus(self) -> bool:
        """Return whether the worker registers this name as a NexusService."""
        registration = workflow.extern_functions().get(
            _registration_key(self._client.name)
        )
        return registration is not None and registration() is not None

    async def list_prompts(self) -> ListPromptsResult:
        return await self._client.list_prompts()

    async def get_prompt(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> GetPromptResult:
        """Get a prompt after converting every argument value with ``str()``.

        OpenAI Agents accepts arbitrary argument values, while the MCP client
        protocol requires ``dict[str, str]``. For example, ``True`` becomes
        ``"True"`` and a mapping uses its Python string representation.
        """
        string_arguments = (
            None
            if arguments is None
            else {key: str(value) for key, value in arguments.items()}
        )
        return await self._client.get_prompt(name, string_arguments)

    async def list_resources(self, cursor: str | None = None) -> ListResourcesResult:
        if cursor is not None:
            raise ValueError(
                "Temporal MCP servers return fully paginated resource lists"
            )
        return await self._client.list_resources()

    async def list_resource_templates(
        self, cursor: str | None = None
    ) -> ListResourceTemplatesResult:
        if cursor is not None:
            raise ValueError(
                "Temporal MCP servers return fully paginated resource template lists"
            )
        return await self._client.list_resource_templates()

    async def read_resource(self, uri: str) -> ReadResourceResult:
        return await self._client.read_resource(uri)
