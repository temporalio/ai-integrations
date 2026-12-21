"""MCP integration tests for the Google Gemini SDK Temporal integration.

Covers the client-side ``McpClientSession`` path (Gemini Developer API) routed
through ``TemporalMcpClientSession``:
- tool discovery + call through a real stdio MCP server on the worker
- worker-side connection pooling and idle eviction
- ``cache_tools`` listing frequency
- full parameter-schema propagation to the model (the MCP wire-format check)
- replay determinism and exact activity-scheduling counts

Only the discovery test spawns the echo server as a stdio subprocess; the
rest connect to the same server over in-memory streams, since they exercise
the pooling, activity, and replay logic rather than the transport.

Plus the server-side pass-through paths that need no shim code:
- Vertex AI ``Tool(mcp_servers=[McpServer(...)])`` config serialization
- Interactions API ``MCPServerToolCallStep`` / ``MCPServerToolResultStep`` rehydration
"""

from __future__ import annotations

import asyncio
import gc
import json
import sys
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from temporalio import workflow
from temporalio.client import Client, WorkflowHistory
from temporalio.google_genai import (
    GoogleGenAIPlugin,
    TemporalAsyncClient,
    TemporalMcpClientSession,
)
from temporalio.google_genai._temporal_interactions import _deserialize
from temporalio.google_genai.testing import (
    GeminiTestServer,
    function_call_response,
    text_response,
)
from temporalio.worker import Replayer
from temporalio.workflow import ActivityConfig
from tests.helpers import new_worker
from tests.test_gemini import (
    GeminiApiCallTracker,
    make_function_call_response,
    make_text_response,
)

_ECHO_SERVER = str(Path(__file__).parent / "echo_mcp_server.py")
# Replay is promised only within a major (see AGENTS.md), so only the histories
# in the current major's folder replay.
REPLAY_MAJOR = 1
_HISTORIES = Path(__file__).parent / "histories" / f"{REPLAY_MAJOR}.x"


@asynccontextmanager
async def _echo_session() -> AsyncGenerator[ClientSession, None]:
    """Yield an initialized session to the echo MCP server over in-memory streams."""
    # Imported here so the sandbox's re-import of this module stays side-effect free.
    from tests.echo_mcp_server import mcp as echo_server

    try:
        from mcp import Client  # type: ignore[attr-defined]
    except ImportError:  # MCP 1.x
        from mcp.shared.memory import (  # type: ignore[attr-defined]
            create_connected_server_and_client_session,  # pyright: ignore[reportAttributeAccessIssue]
        )

        async with create_connected_server_and_client_session(echo_server) as session:
            yield session
        return
    async with Client(echo_server) as client:
        yield client.session


@asynccontextmanager
async def _echo_stdio_session() -> AsyncGenerator[ClientSession, None]:
    """Yield an initialized session to the echo server run as a stdio subprocess."""
    params = StdioServerParameters(command=sys.executable, args=[_ECHO_SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


class _CountingFactory:
    """Wraps the echo factory to count how often a connection is opened."""

    def __init__(self) -> None:
        self.opens = 0

    def __call__(self) -> AbstractAsyncContextManager[ClientSession]:
        self.opens += 1
        return _echo_session()


def _apply_mcp_plugin(
    client: Client,
    mock_responses: list[str],
    mcp_servers: dict,
    mcp_connection_idle_timeout: timedelta | None = None,
) -> tuple[Client, GeminiApiCallTracker]:
    """Build a plugin whose API activities are faked but MCP activities are real.

    Monkeypatches ``GeminiApiCaller.activities`` (so canned generate_content
    responses drive the AFC loop) while leaving the plugin's MCP activities —
    built from ``mcp_servers`` — to hit the real echo server.
    """
    from temporalio.google_genai._gemini_activity import GeminiApiCaller

    tracker = GeminiApiCallTracker(mock_responses)
    original = GeminiApiCaller.activities
    GeminiApiCaller.activities = lambda self: [  # type: ignore[method-assign]
        tracker.gemini_api_client_async_request,
        tracker.gemini_api_client_async_request_streamed,
    ]
    try:
        from google.genai import Client as GeminiClient

        plugin = GoogleGenAIPlugin(
            GeminiClient(api_key="fake-test-key"),
            mcp_servers=mcp_servers,
            mcp_connection_idle_timeout=mcp_connection_idle_timeout,
        )
    finally:
        GeminiApiCaller.activities = original  # type: ignore[method-assign]

    config = client.config()
    config["plugins"] = [plugin]
    return Client(**config), tracker


def _replay_plugin(mcp_servers: dict) -> GoogleGenAIPlugin:
    from google.genai import Client as GeminiClient

    return GoogleGenAIPlugin(
        GeminiClient(api_key="fake-test-key"), mcp_servers=mcp_servers
    )


async def _activity_names(handle: Any) -> list[str]:
    names: list[str] = []
    async for e in handle.fetch_history_events():
        if e.HasField("activity_task_scheduled_event_attributes"):
            names.append(e.activity_task_scheduled_event_attributes.activity_type.name)
    return names


@pytest.fixture(autouse=True)
async def _close_mcp_connections():  # pyright: ignore[reportUnusedFunction]
    """Isolate the module-global MCP connection pool between tests."""
    from temporalio.google_genai import _mcp

    _mcp._CONNECTIONS.clear()
    yield
    for server in list(_mcp._CONNECTIONS):
        await _mcp._evict_connection(server)


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


@workflow.defn
class McpToolWorkflow:
    """generate_content grounded by an MCP tool, via the AFC loop.

    Takes the MCP server name as an argument so each test can use a distinct
    name (the worker-side connection pool is keyed by name and shared across
    activity invocations in the worker process).  The number of tool calls is
    driven entirely by the mocked model responses, not the workflow.
    """

    @workflow.run
    async def run(self, server_name: str, prompt: str) -> str:
        client = TemporalAsyncClient()
        session = TemporalMcpClientSession(
            server_name,
            cache_tools=True,
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30)
            ),
        )
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(tools=[session]),
        )
        return response.text or ""


# ---------------------------------------------------------------------------
# Client-side MCP tests
# ---------------------------------------------------------------------------


async def test_mcp_tool_discovery_and_call(client: Client):
    """The AFC loop discovers + calls a tool on a stdio MCP server via activities."""
    server = "echo_basic"
    new_client, _ = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("echo", {"message": "hello"}),
            make_text_response("Done!"),
        ],
        mcp_servers={server: _echo_stdio_session},
    )

    async with new_worker(new_client, McpToolWorkflow) as worker:
        handle = await new_client.start_workflow(
            McpToolWorkflow.run,
            args=[server, "echo hello"],
            id=f"gemini-mcp-{uuid4()}",
            task_queue=worker.task_queue,
        )
        result = await handle.result()
        names = await _activity_names(handle)

    assert result == "Done!"
    assert names == [
        f"{server}-list-tools",
        "gemini_api_client_async_request",
        f"{server}-call-tool",
        "gemini_api_client_async_request",
    ]


async def test_mcp_connection_pooling(client: Client):
    """Two tool calls in one workflow reuse a single worker-side connection."""
    server = "echo_pool"
    factory = _CountingFactory()
    new_client, _ = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("echo", {"message": "one"}),
            make_function_call_response("echo", {"message": "two"}),
            make_text_response("Done!"),
        ],
        mcp_servers={server: factory},
    )

    async with new_worker(new_client, McpToolWorkflow) as worker:
        handle = await new_client.start_workflow(
            McpToolWorkflow.run,
            args=[server, "echo twice"],
            id=f"gemini-mcp-pool-{uuid4()}",
            task_queue=worker.task_queue,
        )
        assert await handle.result() == "Done!"
        names = await _activity_names(handle)

    # list-tools + two call-tools all served by one lazily-opened connection.
    assert names.count(f"{server}-call-tool") == 2
    assert factory.opens == 1


async def test_mcp_full_schema_propagation(client: Client):
    """The model receives the MCP tool's full parameter schema, not just name."""
    server = "echo_schema"
    new_client, tracker = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("echo", {"message": "hi"}),
            make_text_response("Done!"),
        ],
        mcp_servers={server: _echo_session},
    )

    async with new_worker(new_client, McpToolWorkflow) as worker:
        await new_client.execute_workflow(
            McpToolWorkflow.run,
            args=[server, "echo hi"],
            id=f"gemini-mcp-schema-{uuid4()}",
            task_queue=worker.task_queue,
        )

    # The first generate request carries the tool declarations the SDK built
    # from the MCP list_tools result.
    first = tracker.requests[0].request_dict
    decls = first["tools"][0]["functionDeclarations"]  # type: ignore[index]
    echo_decl = next(d for d in decls if d["name"] == "echo")
    assert "parameters" in echo_decl
    assert "message" in echo_decl["parameters"]["properties"]


async def test_mcp_replay(client: Client):
    """A recorded MCP tool-loop history replays deterministically.

    Besides a history recorded here, this replays ``mcp_v1_tool_calls.json``:
    one ``echo`` call and one failing ``fail`` call, recorded on ``3363a79``
    (main before MCP v2 support) with mcp 1.30.0. The locked and nightly runs
    install MCP v2, so both check that a v2 worker replays a v1 worker's
    history.
    """
    server = "echo_replay"
    new_client, _ = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("echo", {"message": "hello"}),
            make_text_response("Done!"),
        ],
        mcp_servers={server: _echo_session},
    )

    async with new_worker(new_client, McpToolWorkflow) as worker:
        handle = await new_client.start_workflow(
            McpToolWorkflow.run,
            args=[server, "echo hello"],
            id=f"gemini-mcp-replay-{uuid4()}",
            task_queue=worker.task_queue,
        )
        await handle.result()
        history = await handle.fetch_history()

    replayer = Replayer(
        workflows=[McpToolWorkflow],
        plugins=[_replay_plugin({server: _echo_session})],
    )
    await replayer.replay_workflow(history)
    await replayer.replay_workflow(
        WorkflowHistory.from_json(
            "mcp-v1", (_HISTORIES / "mcp_v1_tool_calls.json").read_text()
        )
    )


@workflow.defn
class McpCachedToolsWorkflow:
    @workflow.run
    async def run(self, server_name: str) -> list[str]:
        session = TemporalMcpClientSession(server_name, cache_tools=True)
        first = await session.list_tools()
        first.tools.clear()
        second = await session.list_tools()
        second.tools[0].name = "changed"
        third = await session.list_tools()
        return [tool.name for tool in third.tools]


async def test_mcp_cached_tool_list_is_a_copy(client: Client):
    """Changing a returned tool list does not change the cached list."""
    server = "echo_cache_copy"
    new_client, _ = _apply_mcp_plugin(client, [], mcp_servers={server: _echo_session})
    async with new_worker(new_client, McpCachedToolsWorkflow) as worker:
        handle = await new_client.start_workflow(
            McpCachedToolsWorkflow.run,
            server,
            id=f"gemini-mcp-cache-copy-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        names = await handle.result()
    assert "echo" in names
    assert "changed" not in names
    assert await _activity_names(handle) == [f"{server}-list-tools"]


async def test_mcp_side_effects(client: Client):
    """max_cached_workflows=0: exact ActivityTaskScheduled counts per type."""
    server = "echo_side"
    new_client, _ = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("echo", {"message": "hello"}),
            make_text_response("Done!"),
        ],
        mcp_servers={server: _echo_session},
    )

    async with new_worker(
        new_client, McpToolWorkflow, max_cached_workflows=0
    ) as worker:
        handle = await new_client.start_workflow(
            McpToolWorkflow.run,
            args=[server, "echo hello"],
            id=f"gemini-mcp-side-effects-{uuid4()}",
            task_queue=worker.task_queue,
        )
        await handle.result()
        names = await _activity_names(handle)

    scheduled: dict[str, int] = {}
    for n in names:
        scheduled[n] = scheduled.get(n, 0) + 1
    assert scheduled == {
        f"{server}-list-tools": 1,
        "gemini_api_client_async_request": 2,
        f"{server}-call-tool": 1,
    }


async def test_mcp_via_gemini_test_server(client: Client):
    """GeminiTestServer.plugin(mcp_servers=...) scripts the model, runs MCP for real.

    This is the public testing path — the tests above reach into
    ``GeminiApiCaller`` to also count API calls, but a user testing an
    MCP-grounded workflow should need nothing but ``GeminiTestServer``.
    """
    server = "echo_public"
    test_server = GeminiTestServer(
        [
            function_call_response("echo", {"message": "durable execution"}),
            function_call_response("fail", {"message": "durable execution"}),
            text_response("The echo tool returned: durable execution"),
        ]
    )

    config = client.config()
    config["plugins"] = [test_server.plugin(mcp_servers={server: _echo_session})]
    new_client = Client(**config)

    async with new_worker(new_client, McpToolWorkflow) as worker:
        handle = await new_client.start_workflow(
            McpToolWorkflow.run,
            args=[server, "echo the phrase: durable execution"],
            id=f"gemini-mcp-public-{uuid4()}",
            task_queue=worker.task_queue,
        )
        result = await handle.result()
        names = await _activity_names(handle)

    assert result == "The echo tool returned: durable execution"
    # The MCP activities really ran; only the model HTTP layer was scripted.
    assert names == [
        f"{server}-list-tools",
        "gemini_api_client_async_request",
        f"{server}-call-tool",
        "gemini_api_client_async_request",
        f"{server}-call-tool",
        "gemini_api_client_async_request",
    ]
    # Each tool result reached the model as a function response: the echo as a
    # result, the failing call as an error. google-genai reads the MCP error
    # flag as ``isError`` on MCP v1 and as ``is_error`` on MCP v2.
    echoed, failed = (
        request["contents"][-1]["parts"][0]["functionResponse"]["response"]
        for request in test_server.requests[1:]
    )
    assert "durable execution" in json.dumps(echoed["result"])
    assert "error" in failed


# ---------------------------------------------------------------------------
# Server-side pass-through tests (no shim code)
# ---------------------------------------------------------------------------


def test_vertex_mcp_server_config_serializes():
    """Vertex server-side MCP config round-trips as plain request data."""
    tool = types.Tool(
        mcp_servers=[
            types.McpServer(
                name="weather",
                streamable_http_transport=types.StreamableHttpTransport(
                    url="https://example.com/mcp",
                ),
            )
        ]
    )
    config = types.GenerateContentConfig(tools=[tool])
    dumped = config.model_dump(mode="json", exclude_none=True)
    server = dumped["tools"][0]["mcp_servers"][0]
    assert server["name"] == "weather"
    assert server["streamable_http_transport"]["url"] == "https://example.com/mcp"


def test_interactions_mcp_steps_rehydrate():
    """Interactions API MCP step payloads rehydrate via _deserialize."""
    from google.genai.interactions import InteractionSSEEvent

    call_event: Any = _deserialize(
        {
            "event_type": "step.start",
            "index": 0,
            "step": {
                "type": "mcp_server_tool_call",
                "id": "call-1",
                "name": "lookup",
                "server_name": "weather",
                "arguments": {"city": "Tokyo"},
            },
        },
        InteractionSSEEvent,
    )
    assert call_event.step.type == "mcp_server_tool_call"
    assert call_event.step.server_name == "weather"
    assert call_event.step.arguments == {"city": "Tokyo"}

    result_event: Any = _deserialize(
        {
            "event_type": "step.start",
            "index": 0,
            "step": {
                "type": "mcp_server_tool_result",
                "call_id": "call-1",
                "name": "lookup",
                "server_name": "weather",
                "result": "sunny",
            },
        },
        InteractionSSEEvent,
    )
    assert result_event.step.type == "mcp_server_tool_result"
    assert result_event.step.call_id == "call-1"


# ---------------------------------------------------------------------------
# MCP protocol errors: retryability
# ---------------------------------------------------------------------------


def _failing_factory(error: Exception, *, fail_on_connect: bool = False):
    class _FailingSession:
        async def list_tools(self) -> Any:
            raise error

        async def call_tool(self, name: str, arguments: Any = None) -> Any:  # pyright: ignore[reportUnusedParameter]
            raise error

    @asynccontextmanager
    async def factory() -> AsyncGenerator[Any, None]:
        if fail_on_connect:
            raise error
        yield _FailingSession()

    return factory


@pytest.mark.parametrize("operation", ["list-tools", "call-tool"])
@pytest.mark.parametrize("value_kind", ["none", "object", "coroutine"])
async def test_mcp_factory_return_type_is_non_retryable(
    operation: str, value_kind: str, recwarn: pytest.WarningsRecorder
):
    from temporalio.exceptions import ApplicationError
    from temporalio.google_genai import _mcp
    from temporalio.google_genai._models import _McpCallToolRequest

    async def coroutine() -> None:
        pass

    value: Any = None
    if value_kind == "object":
        value = object()
    elif value_kind == "coroutine":
        value = coroutine()
    server = "invalid-factory"
    kind = type(value)
    coroutine_id = id(value) if value_kind == "coroutine" else None

    # Passed in place of the factory, the value fails when the Worker is built.
    with pytest.raises(TypeError) as type_error:
        _mcp.build_mcp_activities({server: value})
    assert str(type_error.value) == (
        f"MCP server factory {server!r} is "
        f"{kind.__module__}.{kind.__qualname__}, not callable"
    )
    del type_error

    owner_task_id: int | None = None

    def factory() -> Any:
        nonlocal owner_task_id
        owner_task_id = id(asyncio.current_task())
        return value

    # The error must reach only the Activity. asyncio reports a task whose error
    # nobody read when the task is collected.
    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []

    def report(_: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        if id(context.get("task", context.get("future"))) == owner_task_id:
            reported.append(context)
        elif previous_handler is not None:
            previous_handler(loop, context)
        else:
            loop.default_exception_handler(context)

    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(report)
    try:
        if operation == "list-tools":
            call = _mcp.build_list_tools_activity(server, factory)()
        else:
            call = _mcp.build_call_tool_activity(server, factory)(
                _McpCallToolRequest(name="echo", arguments={})
            )
        with pytest.raises(ApplicationError) as exc_info:
            await call
        assert exc_info.value.type == "MCPServerFactoryTypeError"
        assert exc_info.value.non_retryable
        assert f"MCP server factory {server!r} returned" in exc_info.value.message
        assert server not in _mcp._CONNECTIONS
        # Let the loop run its pending callbacks, which still reference the
        # connection, before collecting.
        del exc_info
        del value
        await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(previous_handler)
    assert reported == []
    assert [
        str(warning.message)
        for warning in recwarn
        if coroutine_id is not None
        and issubclass(warning.category, RuntimeWarning)
        and id(warning.source) == coroutine_id
        and "was never awaited" in str(warning.message)
    ] == []


@pytest.mark.parametrize("operation", ["list-tools", "call-tool"])
@pytest.mark.parametrize(
    ("code", "message", "data", "non_retryable"),
    [
        (-32602, "Invalid params", None, True),
        (-32601, "Method not found", None, True),
        (-32700, "Parse error", None, True),
        (-32600, "Invalid request", {"why": "bad"}, True),
        # Transient or unknown: stay retryable.
        (-32603, "Internal error", None, False),
        (-32001, "Request timed out", None, False),
        # A server that lost our session: a retry reconnects, so keep retrying.
        (-32600, "Session terminated", None, False),
        (-32600, "Session not found", None, False),
    ],
)
async def test_mcp_protocol_error_retryability(
    operation: str,
    code: int,
    message: str,
    data: Any,
    non_retryable: bool,
):
    from mcp.types import ErrorData

    from temporalio.exceptions import ApplicationError
    from temporalio.google_genai import _mcp

    server = f"proto-err-{uuid4()}"
    try:
        from mcp import (  # type: ignore[attr-defined]  # mcp>=2
            MCPError,  # pyright: ignore[reportAttributeAccessIssue]
        )

        err: Exception = MCPError(code, message, data)
    except ImportError:  # mcp<2
        from mcp.shared.exceptions import (  # type: ignore[attr-defined]
            McpError,  # pyright: ignore[reportAttributeAccessIssue]
        )

        err = McpError(ErrorData(code=code, message=message, data=data))
    factory = _failing_factory(err)
    if operation == "list-tools":
        act = _mcp.build_list_tools_activity(server, factory)
        call = act()
    else:
        from temporalio.google_genai._models import _McpCallToolRequest

        act = _mcp.build_call_tool_activity(server, factory)
        call = act(_McpCallToolRequest(name="echo", arguments={}))
    with pytest.raises(ApplicationError) as exc_info:
        await call
    assert exc_info.value.non_retryable is non_retryable
    assert exc_info.value.type == "MCPProtocolError"
    assert exc_info.value.details == ((code,) if data is None else (code, data))
    assert exc_info.value.__cause__ is err
    # The broken session is still evicted so the next call reconnects.
    assert server not in _mcp._CONNECTIONS


@pytest.mark.parametrize("operation", ["list-tools", "call-tool"])
@pytest.mark.parametrize("fail_on_connect", [False, True])
async def test_mcp_transport_error_evicts_connection(
    operation: str, fail_on_connect: bool
):
    from temporalio.api.failure.v1 import Failure
    from temporalio.converter import DefaultFailureConverter, DefaultPayloadConverter
    from temporalio.google_genai import _mcp
    from temporalio.google_genai._models import _McpCallToolRequest

    server = f"transport-err-{uuid4()}"
    err = (
        ConnectionRefusedError("Connection refused")
        if fail_on_connect
        else RuntimeError("Connection closed")
    )
    connect = _failing_factory(err, fail_on_connect=fail_on_connect)
    owner_task_id: int | None = None

    def factory() -> AbstractAsyncContextManager[Any]:
        nonlocal owner_task_id
        owner_task_id = id(asyncio.current_task())
        return connect()

    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []

    def report(_: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        if id(context.get("task", context.get("future"))) == owner_task_id:
            reported.append(context)
        elif previous_handler is not None:
            previous_handler(loop, context)
        else:
            loop.default_exception_handler(context)

    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(report)
    try:
        if operation == "list-tools":
            call = _mcp.build_list_tools_activity(server, factory)()
        else:
            call = _mcp.build_call_tool_activity(server, factory)(
                _McpCallToolRequest(name="echo", arguments={})
            )
        with pytest.raises(type(err)) as exc_info:
            await call
        assert exc_info.value is err
        assert server not in _mcp._CONNECTIONS
        failure = Failure()
        DefaultFailureConverter().to_failure(
            exc_info.value, DefaultPayloadConverter(), failure
        )
        assert not failure.application_failure_info.non_retryable
        del exc_info, err, factory, connect
        await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(previous_handler)
    assert reported == []


async def test_mcp_stale_record_does_not_remove_replacement():
    """A closing/failing old connection must not touch its replacement."""
    from temporalio.google_genai import _mcp

    server = f"stale-{uuid4()}"
    closing = asyncio.Event()
    finish = asyncio.Event()

    @asynccontextmanager
    async def old_factory() -> AsyncGenerator[Any, None]:
        yield object()
        closing.set()
        await finish.wait()
        raise RuntimeError("old close failed")

    @asynccontextmanager
    async def new_factory() -> AsyncGenerator[Any, None]:
        yield object()

    old = _mcp._ConnectionRecord(server, old_factory, timedelta(seconds=30))
    _mcp._CONNECTIONS[server] = old
    await old.session()
    close = asyncio.create_task(_mcp._evict_connection(server))
    await closing.wait()
    new = _mcp._ConnectionRecord(server, new_factory, timedelta(seconds=30))
    _mcp._CONNECTIONS[server] = new
    await new.session()
    finish.set()
    await close
    # The old owner's failure must not drop the replacement from the pool.
    assert _mcp._CONNECTIONS.get(server) is new
    assert not new._owner.done()

    # A stale idle-eviction must not close the replacement either.
    await old._maybe_evict()
    assert _mcp._CONNECTIONS.get(server) is new
    assert not new._owner.done()
    await _mcp._evict_connection(server)


async def test_cancelling_one_mcp_caller_leaves_the_other_waiting() -> None:
    """Cancelling one waiter must not cancel the shared MCP connect."""
    from temporalio.google_genai import _mcp

    session = object()
    connected = asyncio.Event()
    release = asyncio.Event()

    def factory() -> Any:
        @asynccontextmanager
        async def connect() -> AsyncGenerator[Any, None]:
            connected.set()
            await release.wait()
            yield session

        return connect()

    server = f"cancel-one-{uuid4()}"
    first = asyncio.create_task(
        _mcp.get_connection(server, factory, timedelta(minutes=5))
    )
    second: asyncio.Task[tuple[Any, Any]] | None = None
    try:
        await connected.wait()
        second = asyncio.create_task(
            _mcp.get_connection(server, factory, timedelta(minutes=5))
        )
        record = _mcp._CONNECTIONS[server]
        for _ in range(50):
            if record._inflight >= 2 and not record._ready.done():
                break
            await asyncio.sleep(0)
        else:
            raise AssertionError("second caller did not wait on the shared connect")

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # The connect, and the caller nobody cancelled, keep going.
        assert not record._ready.cancelled()
        assert not record._owner.done()
        assert not second.done()

        release.set()
        got, held = await second
        assert got is session
        held.release()
    finally:
        release.set()
        pending = [
            task for task in (first, second) if task is not None and not task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await _mcp._evict_connection(server)


async def test_mcp_failure_after_connect_reported_and_creates_fresh_connection() -> (
    None
):
    """A failure after connect is preserved on record, raised by session(), and unhandled task is not logged."""
    import anyio

    from temporalio.google_genai import _mcp

    server = f"post-connect-err-{uuid4()}"
    err = RuntimeError("MCP connection lost after handshake")
    ready = asyncio.Event()
    trigger_fail = asyncio.Event()
    session_obj = object()
    fresh_session = object()
    owner_task_id: int | None = None
    opens = 0

    @asynccontextmanager
    async def controllable_factory() -> AsyncGenerator[Any, None]:
        nonlocal owner_task_id, opens
        opens += 1
        if opens > 1:
            yield fresh_session
            return
        owner_task_id = id(asyncio.current_task())
        try:
            async with anyio.create_task_group() as tg:

                async def failer() -> None:
                    await trigger_fail.wait()
                    raise err

                tg.start_soon(failer)
                ready.set()
                yield session_obj
        except* RuntimeError:
            raise err

    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []

    def report(_: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        if id(context.get("task", context.get("future"))) == owner_task_id:
            reported.append(context)
        elif previous_handler is not None:
            previous_handler(loop, context)
        else:
            loop.default_exception_handler(context)

    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(report)

    try:
        # 1. Create connection and allow it to become ready successfully
        conn, record = await _mcp.get_connection(
            server, controllable_factory, timedelta(minutes=5)
        )
        assert conn is session_obj
        record.release()

        # 2. Trigger an exception after the session has been established
        trigger_fail.set()
        await asyncio.wait([record._owner])
        assert record._owner.exception() is None

        # 3. Verify that the existing connection record reports the original exception when session() is called again
        with pytest.raises(RuntimeError) as exc_info:
            await record.session()
        assert exc_info.value is err

        # 4. Verify that a subsequent connection attempt creates a fresh connection
        fresh_conn, fresh_record = await _mcp.get_connection(
            server, controllable_factory, timedelta(minutes=5)
        )
        assert fresh_conn is fresh_session
        assert fresh_record is not record
        fresh_record.release()

        # 5. Verify that no Task exception was never retrieved warning is emitted
        del exc_info, err, record
        await asyncio.sleep(0)
        gc.collect()
        assert reported == []
    finally:
        loop.set_exception_handler(previous_handler)
        await _mcp._evict_connection(server)
