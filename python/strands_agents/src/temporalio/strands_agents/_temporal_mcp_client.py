from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from strands.tools import ToolProvider
from strands.tools.mcp import ToolFilters
from strands.types.tools import AgentTool

from temporalio import workflow
from temporalio.common import Priority, RetryPolicy
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.exceptions import ApplicationError
from temporalio.workflow import (
    ActivityCancellationType,
    ActivityConfig,
    VersioningIntent,
)

from ._temporal_mcp_tool import TemporalMCPTool

if TYPE_CHECKING:
    from temporalio.mcp import TemporalMCPClient as DurableMCPClient


class MCPToolNameConflictError(  # pyright: ignore[reportUnsafeMultipleInheritance]
    ApplicationError, ValueError
):
    """An MCP tool has the name of another tool of the same agent.

    ``TemporalAgent`` raises it before a model call when a listed tool's name
    is taken, or differs from a taken name only by ``-`` or ``_``. It is a
    non-retryable ``ApplicationError``, so it fails the Workflow when it escapes
    the Workflow's run method or a Signal handler, instead of retrying the
    Workflow Task, whether ``StrandsPlugin`` is on the client or only on the
    Worker. Escaping an Update handler, it fails only that Update.
    """

    def __init__(self, message: str) -> None:
        """Initialize the error with Strands' message and the tools' sources."""
        super().__init__(message, type="MCPToolNameConflictError", non_retryable=True)
        # ApplicationError puts the type before the message in str(); keep the
        # message as Strands words it.
        self.args = (message,)


class TemporalMCPClient(ToolProvider):
    """Workflow-side handle to an MCP server registered on the worker.

    The ``mcp.Client`` factory lives worker-side via
    ``StrandsPlugin(mcp_clients={"server": lambda: Client(...)})``. This handle
    carries the server name (which selects the registered factory), the tool
    ``prefix`` and ``tool_filters``, and the per-call activity options. MCP
    operations run as the ``temporalio.mcp.{server}.list-tools`` and
    ``temporalio.mcp.{server}.call-tool`` activities from ``temporalio-mcp``.
    Tool discovery is dispatched from inside the workflow by ``TemporalAgent``
    before each model call.

    ``cache_tools`` controls how often that listing happens. When ``False``
    (the default) the tools are re-listed on every agent turn, so an MCP server
    restarted mid-workflow (with tools added, removed, or renamed) is picked up.
    When ``True`` the tools are listed once at the beginning of the workflow and
    reused for its lifetime. Each listing records the server's full tool list
    in the workflow history, before ``tool_filters`` apply, so for a server
    with many tools prefer ``cache_tools=True``.

    ``prefix`` and ``tool_filters`` work as on Strands' ``MCPClient``: the agent
    sees ``{prefix}_{name}``, and filters match the server's tool name. A
    callable filter receives the workflow-side ``TemporalMCPTool``, a Strands
    ``MCPAgentTool`` whose ``mcp_client`` is the durable client, and runs in the
    workflow, so it must be deterministic.

    ``factory_argument`` goes to the server's factory when that factory takes
    one positional parameter (see ``StrandsPlugin``); it is ``None`` by
    default. A non-``None`` argument opens a fresh worker-side client for every
    activity instead of sharing the worker's pooled connection, and with a
    factory that takes no arguments it fails the activity without a retry. The
    argument is recorded in workflow history, so it must be a stable,
    non-secret identifier, such as the id of the caller the run acts for; the
    worker-side factory resolves it into URLs, tokens and other secrets. It
    must be a JSON value: ``None``, ``str``, ``int``, ``float``, ``bool``, or a
    ``list`` or ``str``-keyed ``dict`` of those, exactly. It reaches the
    activity through the payload converter, which records any other value as
    JSON (``bytes`` as a ``str``, a ``tuple`` as a ``list``), so the factory
    would not receive it as sent; the constructor raises ``TypeError`` for such
    a value, wherever it is nested, and for a ``str`` with a surrogate code
    point (what ``surrogateescape`` decoding leaves for an undecodable byte),
    which the converter cannot encode at all. The constructor also encodes the
    value with the payload converter and decodes it again, as the activity
    will, and raises ``TypeError`` when that fails or yields another value:
    pydantic-core's JSON parser, which the plugin's converter uses, stops at
    an ``int`` of 4300 characters, sign included, and at 200 nested levels,
    one of them the activity's request. In a workflow the check uses the
    worker's converter; elsewhere, the plugin's default.

    The activity options apply to every MCP activity. With neither
    ``start_to_close_timeout`` nor ``schedule_to_close_timeout``, a one-minute
    ``start_to_close_timeout`` applies. The default retry policy retries a
    failed activity, such as one whose MCP server is down, without limit; set
    ``retry_policy`` or ``schedule_to_close_timeout`` to bound it.

    Construct once at module level, or inside the workflow when the
    ``factory_argument`` depends on the run, and pass to
    ``TemporalAgent(tools=[...])``. Multiple handles may reference the same
    server name with different activity options, prefixes or factory
    arguments. On one agent, two handles of a server must not list the same
    name: give them different prefixes or disjoint ``tool_filters``.
    """

    def __init__(
        self,
        server: str,
        *,
        cache_tools: bool = False,
        prefix: str | None = None,
        tool_filters: ToolFilters | None = None,
        factory_argument: Any = None,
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
        """Configure the server name, tool naming and filtering, and activity options."""
        try:
            from temporalio.mcp import TemporalMCPClient as DurableMCPClient
        except ImportError as err:
            raise RuntimeError(
                "TemporalMCPClient requires the 'mcp' extra and MCP Python SDK v2; "
                "install temporalio-strands-agents[mcp]"
            ) from err
        found = _not_json(factory_argument, "factory_argument")
        if found is not None:
            raise TypeError(
                f"TemporalMCPClient {server!r} factory_argument must be a JSON "
                "value (None, str, int, float, bool, or a list or str-keyed dict "
                "of those), which the payload converter passes to the factory as "
                f"sent; got {found}"
            )
        problem = _not_decoded(factory_argument)
        if problem is not None:
            raise TypeError(
                f"TemporalMCPClient {server!r} factory_argument must survive the "
                f"payload converter, which carries it to the factory, but {problem}"
            )
        self._server = server
        self._cache_tools = cache_tools
        self._prefix = prefix
        self._tool_filters = tool_filters
        self._tools: list[AgentTool] = []
        self._fetched = False
        self._client: DurableMCPClient = DurableMCPClient(
            server,
            activity_config=ActivityConfig(
                task_queue=task_queue,
                schedule_to_close_timeout=schedule_to_close_timeout,
                schedule_to_start_timeout=schedule_to_start_timeout,
                start_to_close_timeout=start_to_close_timeout,
                heartbeat_timeout=heartbeat_timeout,
                retry_policy=retry_policy,
                cancellation_type=cancellation_type,
                versioning_intent=versioning_intent,
                summary=summary,
                priority=priority,
            ),
            # TemporalAgent stops calling _refresh once a cached listing is fetched.
            cache_tools_list=False,
            factory_argument=factory_argument,
        )

    @property
    def server(self) -> str:
        """MCP server name registered on the worker."""
        return self._server

    async def load_tools(self, **_kwargs: Any) -> Sequence[AgentTool]:
        """Return no tools; ``TemporalAgent`` adds them before each model call.

        Strands invokes this once at ``Agent`` construction on a separate
        ``run_async`` thread that has no workflow runtime, so the tools cannot
        be listed here. ``TemporalAgent`` adds them from a
        ``BeforeModelCallEvent`` hook, which lists them by calling ``_refresh``
        and checks their names, for an agent built before or after a listing.
        Until its first model call, an agent has none of these tools.
        """
        return []

    async def _refresh(self) -> None:
        """List the server's tools via the ``list-tools`` activity.

        Runs on the workflow event loop (dispatched from ``TemporalAgent``'s
        hook), so the activity result is recorded in history and replay-safe.
        """
        listed = await self._client.list_tools()
        tools = [
            TemporalMCPTool(self._client, tool, self._prefix) for tool in listed.tools
        ]
        self._tools = [tool for tool in tools if _included(tool, self._tool_filters)]
        self._fetched = True

    def add_consumer(self, consumer_id: Any, **_kwargs: Any) -> None:
        """No-op; consumer tracking is handled by the underlying MCP client."""
        return None

    def remove_consumer(self, consumer_id: Any, **_kwargs: Any) -> None:
        """No-op; consumer tracking is handled by the underlying MCP client."""
        return None


_JSON_SCALARS: tuple[type, ...] = (int, bool, type(None))


def _not_json(value: object, path: str) -> str | None:
    """Return where ``value`` first departs from JSON, or ``None`` if nowhere.

    Exact types only: the payload converter records a subclass, such as a
    ``StrEnum`` member, as its base value, a ``tuple`` or ``set`` as a list and
    a non-``str`` key as a string, so the factory would not get those as sent.
    A ``str`` must encode as UTF-8: the converter cannot encode a surrogate
    code point, such as the one ``surrogateescape`` decoding leaves for an
    undecodable byte, and would fail when the activity is scheduled. JSON has
    no NaN or infinity, and ``_not_decoded`` could not compare a NaN anyway.
    """
    if type(value) is str:
        return _surrogate(value, f"str at {path}")
    if type(value) is float:
        return None if math.isfinite(value) else f"non-finite float {value!r} at {path}"
    kind = type(value)
    if kind in _JSON_SCALARS:
        return None
    if kind is list:
        for index, item in enumerate(cast("list[object]", value)):
            found = _not_json(item, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if kind is dict:
        for key, item in cast("dict[object, object]", value).items():
            if type(key) is not str:
                return f"{type(key).__name__} key {key!r} in {path}"
            found = _surrogate(key, f"str key {key!r} in {path}")
            if found is None:
                found = _not_json(item, f"{path}[{key!r}]")
            if found is not None:
                return found
        return None
    return f"{kind.__name__} at {path}"


def _not_decoded(value: object) -> str | None:
    """Return why the payload converter cannot carry ``value``, or ``None``.

    ``_not_json`` rules out what the converter would record as another value;
    this rules out what it cannot decode in the activity, before the factory
    runs, by decoding what it encodes: pydantic-core's JSON parser stops at an
    int of 4300 characters, sign included, and at 200 nested levels. In a
    workflow the converter is the worker's, which encodes the request; a
    handle built elsewhere is checked against the plugin's default.
    """
    converter = (
        workflow.payload_converter()
        if workflow.in_workflow()
        else pydantic_data_converter.payload_converter
    )
    # The activity's request is an object with the argument as one field, so
    # a dict around it nests it as deeply as the request does.
    request = {"factory_argument": value}
    try:
        [decoded] = converter.from_payloads(converter.to_payloads([request]))
    except ValueError as err:
        return f"the converter cannot decode what it encodes: {_reason(err)}"
    if decoded != request:
        return "the converter decodes it as another value"
    return None


def _reason(err: ValueError) -> str:
    """Return the first message of a pydantic ``ValidationError``, else ``str(err)``."""
    # pydantic is not a declared dependency, so its error type is duck-typed.
    errors = getattr(err, "errors", None)
    if callable(errors):
        details = cast("list[Mapping[str, object]]", errors())
        if details:
            return str(details[0].get("msg", err))
    return str(err)


def _surrogate(text: str, where: str) -> str | None:
    """Return the first surrogate code point in ``text``, or ``None`` if none."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as err:
        return f"surrogate {text[err.start]!r} in {where}"
    return None


def _included(tool: TemporalMCPTool, filters: ToolFilters | None) -> bool:
    """Apply ``tool_filters`` the way Strands' ``MCPClient`` does."""
    if not filters:
        return True
    if "allowed" in filters and not _matches(tool, filters["allowed"]):
        return False
    return not ("rejected" in filters and _matches(tool, filters["rejected"]))


def _matches(tool: TemporalMCPTool, patterns: Sequence[Any]) -> bool:
    # Same order as Strands; like Strands, it ignores other entries.
    name = tool.mcp_tool.name
    for pattern in patterns:
        if callable(pattern):
            if pattern(tool):
                return True
        elif isinstance(pattern, re.Pattern):
            if cast("re.Pattern[str]", pattern).match(name):
                return True
        elif isinstance(pattern, str):
            if pattern == name:
                return True
    return False
