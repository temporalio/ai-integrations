"""MCP servers whose tools run as Temporal Activities."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from locus.core.media import encode_image
from locus.tools.decorator import Tool
from locus.tools.output import ToolOutput
from temporalio import workflow
from temporalio.common import Priority, RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.workflow import (
    ActivityCancellationType,
    ActivityConfig,
    VersioningIntent,
)

if TYPE_CHECKING:
    from mcp.types import CallToolResult
    from mcp.types import Tool as MCPTool

    from temporalio.mcp import TemporalMCPClient as DurableMCPClient

_INSTALL_HINT = (
    "requires the 'mcp' extra and MCP Python SDK v2; install temporalio-locus[mcp]"
)


class TemporalMCPClient:
    """Workflow-side handle to an MCP server registered on the Worker.

    The ``mcp.Client`` factory lives on the Worker, in
    ``LocusPlugin(mcp_clients={"orders": lambda: Client(...)})``. This handle
    carries the server's name, which selects that factory, and the Activity
    options of its calls. Listing the server's tools runs as the
    ``temporalio.mcp.{server}.list-tools`` Activity and every tool call as a
    ``temporalio.mcp.{server}.call-tool`` Activity, from ``temporalio-mcp``.

    Pass it to a Locus agent as Locus's own ``MCPClient`` is passed, or load
    the tools yourself::

        orders = TemporalMCPClient("orders", start_to_close_timeout=timedelta(seconds=30))
        agent = Agent(model=..., mcp_servers=[orders])
        # or
        agent = Agent(model=..., tools=await orders.load_tools())

    The tools are listed once per handle and reused; pass
    ``cache_tools=False`` to list them on every ``load_tools`` call. Each
    listing records the server's full tool list in Event History.

    ``prefix`` names the tools ``{prefix}_{name}`` for the model.
    ``allowed_tools`` keeps only the named tools, by the server's names.

    The Activity options apply to both Activities. With neither
    ``start_to_close_timeout`` nor ``schedule_to_close_timeout``, a one-minute
    ``start_to_close_timeout`` applies. A tool call's Activity ``summary`` is
    the tool's name unless ``summary`` is given.

    A tool the server reports as failed (``isError``) is handed to the model
    as a tool error. So is a tool call whose Activity fails after its
    retries, as Locus does for any tool that raises.

    When the Worker registers the name as a ``temporalio.mcp.NexusService``,
    listing and tool calls are Nexus operations, configured by the
    registration. Set ``summary`` only: an Activity option raises a
    non-retryable ``ApplicationError`` of type ``MCPUnsupportedOption`` when
    the client is built in workflow code. A failed operation is a tool error.
    A tool call's operation summary is ``summary``, else the registration's
    summary, else the tool's name.
    """

    def __init__(
        self,
        server: str,
        *,
        prefix: str | None = None,
        allowed_tools: Sequence[str] | None = None,
        cache_tools: bool = True,
        task_queue: str | None = None,
        schedule_to_close_timeout: timedelta | None = None,
        schedule_to_start_timeout: timedelta | None = None,
        start_to_close_timeout: timedelta | None = None,
        heartbeat_timeout: timedelta | None = None,
        retry_policy: RetryPolicy | None = None,
        cancellation_type: ActivityCancellationType = ActivityCancellationType.TRY_CANCEL,
        versioning_intent: VersioningIntent | None = None,
        summary: str | None = None,
        priority: Priority = Priority.default,
    ) -> None:
        """Configure the server name, tool naming and filtering, and Activity options."""
        self._server = server
        self._prefix = prefix
        self._allowed = None if allowed_tools is None else frozenset(allowed_tools)
        self._summary = summary
        self._config = ActivityConfig(
            task_queue=task_queue,
            schedule_to_close_timeout=schedule_to_close_timeout,
            schedule_to_start_timeout=schedule_to_start_timeout,
            start_to_close_timeout=start_to_close_timeout,
            retry_policy=retry_policy,
            cancellation_type=cancellation_type,
            versioning_intent=versioning_intent,
            priority=priority,
        )
        if heartbeat_timeout is not None:
            # Left out, temporalio-mcp applies its own default.
            self._config["heartbeat_timeout"] = heartbeat_timeout
        # Only the defaults are allowed on a Nexus route, which has no
        # Activities.
        self._activity_options = [
            name
            for name, value, default in (
                ("task_queue", task_queue, None),
                ("schedule_to_close_timeout", schedule_to_close_timeout, None),
                ("schedule_to_start_timeout", schedule_to_start_timeout, None),
                ("start_to_close_timeout", start_to_close_timeout, None),
                ("heartbeat_timeout", heartbeat_timeout, None),
                ("retry_policy", retry_policy, None),
                (
                    "cancellation_type",
                    cancellation_type,
                    ActivityCancellationType.TRY_CANCEL,
                ),
                ("versioning_intent", versioning_intent, None),
                ("priority", priority, Priority.default),
            )
            if value != default
        ]
        self._cache_tools = cache_tools
        # The Nexus registration's operation options, or None for a factory.
        # Read in the workflow, where the registration is known.
        self._nexus_config: Mapping[str, Any] | None = None
        self._route_checked = False
        self._lister: DurableMCPClient | None = None
        # Fail here, not on first use, when the mcp extra is missing.
        self._durable(None, cache_tools_list=False)
        # Locus logs and skips a server whose load_tools raises, so a bad
        # option fails here, where the workflow code builds the client.
        if workflow.in_workflow():
            self._check_route()

    @property
    def server(self) -> str:
        """MCP server name registered on the Worker."""
        return self._server

    @property
    def label(self) -> str:
        """The name Locus logs this server under."""
        return f"mcp:{self._server}"

    @property
    def _nexus(self) -> bool:
        return self._nexus_config is not None

    def _check_route(self) -> None:
        """Read the Worker's registration of this name and check the options."""
        if self._route_checked:
            return
        try:
            from temporalio.mcp._nexus import _registration_key
        except ImportError:
            # This temporalio-mcp has no NexusService.
            registration = None
        else:
            registration = workflow.extern_functions().get(
                _registration_key(self._server)
            )
        route = registration() if registration is not None else None
        if route is not None:
            if self._activity_options:
                raise ApplicationError(
                    f"Nexus MCP server {self._server!r} does not support Activity "
                    f"options: {', '.join(self._activity_options)}. Set Nexus "
                    "operation options on its NexusService registration.",
                    type="MCPUnsupportedOption",
                    non_retryable=True,
                )
            self._nexus_config = route.get("nexus_operation_config") or {}
        self._route_checked = True

    def _durable(
        self, summary: str | None, *, cache_tools_list: bool
    ) -> DurableMCPClient:
        try:
            from temporalio.mcp import TemporalMCPClient as DurableMCPClient
        except ImportError as err:
            raise RuntimeError(f"TemporalMCPClient {_INSTALL_HINT}") from err
        if self._nexus:
            # A Nexus route refuses activity_config. The summary goes with each
            # operation instead, in _nexus_options.
            return DurableMCPClient(self._server, cache_tools_list=cache_tools_list)
        config = ActivityConfig(**self._config)
        if summary is not None:
            config["summary"] = summary
        return DurableMCPClient(
            self._server, activity_config=config, cache_tools_list=cache_tools_list
        )

    def _nexus_options(self, summary: str | None) -> dict[str, Any]:
        """The Nexus operation options of one list_tools or call_tool."""
        if not self._nexus or summary is None:
            return {}
        return {"nexus_operation_config": {"summary": summary}}

    async def load_tools(self, metadata: Mapping[str, Any] | None = None) -> list[Tool]:
        """List the server's tools and return them as Locus tools.

        ``metadata`` is the run's metadata, which Locus passes when it attaches
        ``mcp_servers``. It is not sent to the Worker.
        """
        del metadata
        if self._lister is None:
            self._check_route()
            self._lister = self._durable(
                self._summary, cache_tools_list=self._cache_tools
            )
        listed = await self._lister.list_tools(**self._nexus_options(self._summary))
        return [
            self._tool(tool)
            for tool in listed.tools
            if self._allowed is None or tool.name in self._allowed
        ]

    def _tool(self, tool: MCPTool) -> Tool:
        summary = self._summary or tool.name
        client = self._durable(summary, cache_tools_list=False)
        # A summary on the NexusService registration applies unless the client
        # sets one; the tool's name applies only when neither does.
        options = self._nexus_options(
            self._summary
            if self._nexus_config and self._nexus_config.get("summary") is not None
            else summary
        )
        name = tool.name

        async def call(**arguments: Any) -> str:
            return _tool_output(await client.call_tool(name, arguments, **options))

        return _locus_tool(
            name=f"{self._prefix}_{name}" if self._prefix else name,
            description=tool.description or "",
            parameters=dict(tool.input_schema),
            fn=call,
            output_schema=tool.output_schema,
        )


def _locus_tool(
    *,
    name: str,
    description: str,
    parameters: dict[str, Any],
    fn: Callable[..., Any],
    output_schema: dict[str, Any] | None,
) -> Tool:
    # The server's input schema is the tool's parameters as they are, so the
    # model sees the server's argument names.
    fields: dict[str, Any] = {}
    if "output_schema" in Tool.model_fields and isinstance(output_schema, dict):
        fields["output_schema"] = output_schema
    return Tool(
        name=name, description=description, parameters=parameters, fn=fn, **fields
    )


def _tool_output(result: CallToolResult) -> ToolOutput:
    """An MCP tool result as Locus hands it to the model and the application."""
    parts: list[str] = []
    blocks: list[dict[str, Any]] = []
    for item in result.content:
        if item.type != "text":
            blocks.append(
                item.model_dump(mode="json", by_alias=True, exclude_none=True)
            )
        parts.append(_block_text(item))
    structured = result.structured_content
    structured = structured if isinstance(structured, dict) else None
    if parts:
        text = "\n".join(parts)
    elif structured is not None:
        # Not every server mirrors its structured content as text, and a model
        # shown an empty result reads it as "nothing found".
        text = json.dumps(structured, default=str)
    else:
        text = ""
    return ToolOutput(
        text,
        structured_content=structured,
        content_blocks=blocks or None,
        is_error=result.is_error is True,
    )


def _block_text(item: Any) -> str:
    """What the model reads for one content block, as Locus's MCP client renders it."""
    if item.type == "text":
        return str(item.text)
    if item.type == "image":
        try:
            return encode_image(
                base64.b64decode(item.data, validate=True), item.mime_type
            )
        except (binascii.Error, ValueError):
            return f"[image: {item.mime_type}]"
    if item.type == "audio":
        return f"[audio: {item.mime_type}]"
    if item.type == "resource":
        text = getattr(item.resource, "text", None)
        if isinstance(text, str):
            return text
        mime = getattr(item.resource, "mime_type", None) or "binary"
        return f"[resource: {item.resource.uri} ({mime})]"
    if item.type == "resource_link":
        return f"[resource link: {item.name} {item.uri}]"
    return f"[{item.type}]"
