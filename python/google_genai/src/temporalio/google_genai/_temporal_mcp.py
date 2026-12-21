"""Temporal-aware ``mcp.ClientSession`` shim.

``TemporalMcpClientSession`` is an ``mcp.ClientSession`` subclass that the user
places in ``generate_content(config=GenerateContentConfig(tools=[...]))`` just
like a real MCP session.  The Gemini SDK recognizes it via
``isinstance(tool, McpClientSession)`` and, inside ``generate_content`` (which
runs in the workflow), calls only two methods on it: ``list_tools()`` at tool
discovery and ``call_tool(name, arguments)`` in the automatic-function-calling
loop.  Both are overridden here to dispatch to the ``{server}-list-tools`` /
``{server}-call-tool`` activities, so the real ``mcp.ClientSession`` lives only
on the worker (registered via ``GoogleGenAIPlugin(mcp_servers=...)``).

This mirrors strands' ``TemporalMCPClient``: the handle carries only the server
name (which selects the worker-side factory) plus activity options; the
connection factory is never passed to the workflow or the root client.

A name registered as ``temporalio.mcp.NexusService`` routes both methods to
``temporalio.mcp.TemporalMCPClient`` instead, which runs them as Nexus
operations in the workflow.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from mcp import ClientSession
from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams

from temporalio import workflow as temporal_workflow
from temporalio.exceptions import ApplicationError, is_cancelled_exception
from temporalio.google_genai._google_genai_plugin import _nexus_route_key
from temporalio.google_genai._models import _McpCallToolRequest
from temporalio.workflow import ActivityConfig

if TYPE_CHECKING:
    from temporalio.mcp import TemporalMCPClient

try:
    from mcp.shared.dispatcher import ProgressFnT  # type: ignore[import-not-found]
except ImportError:  # MCP 1.x
    from mcp.shared.session import ProgressFnT  # type: ignore[no-redef]

_DEFAULT_MCP_TIMEOUT = timedelta(seconds=60)


class TemporalMcpClientSession(ClientSession):
    """``mcp.ClientSession`` whose tool discovery and calls run as activities.

    Construct inside a workflow and pass it in the ``tools`` list of a
    ``generate_content`` call.  The matching server name must be registered on
    the worker via ``GoogleGenAIPlugin(mcp_servers={name: factory})``.

    ``cache_tools`` controls how often tools are listed.  When ``False`` (the
    default) the ``{server}-list-tools`` activity runs each time the SDK
    discovers tools (i.e. per ``generate_content`` call), so a server whose
    tools changed mid-workflow is picked up.  When ``True`` the first listing is
    cached on this instance and reused for its lifetime (replay-safe in-workflow
    state).

    Args:
        server_name: Name selecting the worker-side factory; also the activity
            prefix (``{server_name}-list-tools`` / ``{server_name}-call-tool``).
        cache_tools: Cache the tool listing after the first call.
        activity_config: Activity configuration (timeouts, retry policy, etc.)
            for the MCP activities.  Defaults to a 60-second
            ``start_to_close_timeout``.

    When the worker registers ``server_name`` as a ``temporalio.mcp.NexusService``,
    ``list_tools`` and ``call_tool`` run as Nexus operations through
    ``temporalio.mcp.TemporalMCPClient``. The Nexus operation options come from
    the ``NexusService``. That route rejects ``activity_config``, pagination
    arguments, request metadata, ``read_timeout_seconds`` and
    ``progress_callback`` with a non-retryable ``ApplicationError`` of type
    ``MCPUnsupportedOption``.
    """

    def __init__(  # pyright: ignore[reportMissingSuperCall]
        self,
        server_name: str,
        *,
        cache_tools: bool = False,
        activity_config: ActivityConfig | None = None,
    ) -> None:
        """Initialize without calling super (no real streams exist here)."""
        self._server_name = server_name
        self._cache_tools = cache_tools
        self._cached_tools: ListToolsResult | None = None
        self._has_activity_config = activity_config is not None
        self._nexus: TemporalMCPClient | None = None
        self._activity_config: ActivityConfig = (
            ActivityConfig(start_to_close_timeout=_DEFAULT_MCP_TIMEOUT)
            if activity_config is None
            else activity_config
        )

    def _config(self, summary: str) -> ActivityConfig:
        config: ActivityConfig = {**self._activity_config}
        if "summary" not in config:
            config["summary"] = summary
        return config

    def _nexus_client(self) -> TemporalMCPClient | None:
        """Return the Nexus client when this plugin registers the name as Nexus.

        Reading the registration starts no command, so an Activity-backed
        server records the same history as before.
        """
        if self._nexus is not None:
            return self._nexus
        if (
            temporal_workflow.extern_functions().get(
                _nexus_route_key(self._server_name)
            )
            is None
        ):
            return None
        if self._has_activity_config:
            raise ApplicationError(
                f"Nexus MCP server {self._server_name!r} does not support "
                "activity_config. Set Nexus operation options on its NexusService.",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )
        # Imported here: temporalio-mcp is in the optional nexus extra, and the
        # plugin registers the name only when it is installed.
        from temporalio.mcp import TemporalMCPClient

        # This session keeps its own tool cache, so both routes cache the same way.
        self._nexus = TemporalMCPClient(self._server_name, cache_tools_list=False)
        return self._nexus

    def _reject_unsupported(self, **options: Any) -> None:
        names = [name for name, value in options.items() if value is not None]
        if names:
            raise ApplicationError(
                f"Nexus MCP server {self._server_name!r} does not support "
                f"{', '.join(names)}",
                type="MCPUnsupportedOption",
                non_retryable=True,
            )

    async def list_tools(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        cursor: str | None = None,
        *,
        params: PaginatedRequestParams | None = None,
    ) -> ListToolsResult:
        """List the server's tools via the ``{server}-list-tools`` activity.

        A Nexus registration runs the ``list_tools`` Nexus operation instead.
        """
        # Check the Nexus options before the cache, so the result does not
        # depend on whether the tool list is cached.
        nexus = self._nexus_client()
        if nexus is not None:
            # The Nexus list_tools operation returns one page.
            self._reject_unsupported(cursor=cursor, params=params)
        if self._cache_tools and self._cached_tools is not None:
            # A copy, so a caller that changes the result does not change the cache.
            return self._cached_tools.model_copy(deep=True)
        if nexus is not None:
            result = await nexus.list_tools()
        else:
            result = await temporal_workflow.execute_activity(
                f"{self._server_name}-list-tools",
                result_type=ListToolsResult,
                **self._config(f"mcp.{self._server_name}.list_tools"),
            )
        if self._cache_tools:
            self._cached_tools = result.model_copy(deep=True)
        return result

    async def call_tool(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: float | timedelta | None = None,
        progress_callback: ProgressFnT | None = None,
        *,
        meta: dict[str, Any] | None = None,
    ) -> CallToolResult:
        """Call a tool via the ``{server}-call-tool`` activity.

        A Nexus registration runs the Nexus operation named ``name`` instead. A
        failed operation returns a result with ``isError`` set.
        """
        nexus = self._nexus_client()
        if nexus is not None:
            self._reject_unsupported(
                read_timeout_seconds=read_timeout_seconds,
                progress_callback=progress_callback,
                meta=meta,
            )
            try:
                return await nexus.call_tool(name, arguments)
            except Exception as error:
                # Temporal reports a cancelled operation as an Exception, and
                # the Gemini SDK turns every Exception from a tool into a tool
                # error and calls the model again. When the workflow is being
                # cancelled, raise CancelledError, so the cancellation stops the
                # run as it does in plain asyncio.
                task = asyncio.current_task()
                if (
                    task is not None
                    and task.cancelling()
                    and is_cancelled_exception(error)
                ):
                    raise asyncio.CancelledError() from error
                raise
        return await temporal_workflow.execute_activity(
            f"{self._server_name}-call-tool",
            _McpCallToolRequest(name=name, arguments=arguments or {}),
            result_type=CallToolResult,
            **self._config(f"mcp.{self._server_name}.call_tool:{name}"),
        )
