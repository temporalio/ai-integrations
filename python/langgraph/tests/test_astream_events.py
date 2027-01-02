"""``astream_events`` completes in a Workflow as it does outside Temporal.

LangChain's ``astream_events`` sends events through ``_MemoryStream``, which
calls ``loop.call_soon_threadsafe`` and ``loop.is_closed``. The Workflow event
loop does not implement either, so without the plugin's shim those callbacks
logged ``NotImplementedError`` and the ``async for`` loop hung forever.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import warnings
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from langgraph.graph import (  # pyright: ignore[reportMissingTypeStubs]
    END,
    START,
    StateGraph,
)
from typing_extensions import TypedDict

from temporalio import workflow
from temporalio.client import Client
from temporalio.langgraph import LangGraphPlugin, graph
from temporalio.langgraph._interceptor import _support_workflow_thread_callbacks
from temporalio.worker import Replayer, Worker


class State(TypedDict):
    text: str


def shout(state: State) -> dict[str, str]:
    return {"text": state["text"].upper()}


@workflow.defn
class StreamEventsWorkflow:
    @workflow.run
    async def run(self, text: str) -> list[str]:
        app = graph("stream-events").compile()
        return [
            event["event"]
            async for event in app.astream_events({"text": text}, version="v2")
        ]


async def test_astream_events_in_workflow_and_replay(client: Client) -> None:
    g = StateGraph(State)
    g.add_node("shout", shout, metadata={"execute_in": "activity"})
    g.add_edge(START, "shout")
    g.add_edge("shout", END)

    expected = [
        event["event"]
        async for event in g.compile().astream_events({"text": "hi"}, version="v2")
    ]
    assert len(expected) > 0

    task_queue = f"astream-events-{uuid4()}"
    plugin = LangGraphPlugin(
        graphs={"stream-events": g},
        default_activity_options={"start_to_close_timeout": timedelta(seconds=10)},
    )
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[StreamEventsWorkflow],
        plugins=[plugin],
    ):
        handle = await client.start_workflow(
            StreamEventsWorkflow.run,
            "hi",
            id=f"astream-events-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=10),
        )
        events = await asyncio.wait_for(handle.result(), timeout=10)

    assert events == expected

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Module .* was imported after initial workflow load"
        )
        await Replayer(
            workflows=[StreamEventsWorkflow], plugins=[plugin]
        ).replay_workflow(await handle.fetch_history())


def test_workflow_thread_callbacks_only_allow_workflow_thread() -> None:
    loop = asyncio.new_event_loop()
    try:
        active_thread_id: int | None = threading.get_ident()

        def not_implemented(*_args: Any, **_kwargs: Any) -> Any:
            raise NotImplementedError

        setattr(loop, "call_soon_threadsafe", not_implemented)
        setattr(loop, "is_closed", not_implemented)
        setattr(loop, "get_thread_id", lambda: active_thread_id)

        _support_workflow_thread_callbacks(loop)
        installed_cb = loop.call_soon_threadsafe
        _support_workflow_thread_callbacks(loop)
        assert loop.call_soon_threadsafe is installed_cb

        assert loop.is_closed() is False

        var: contextvars.ContextVar[str] = contextvars.ContextVar("var", default="init")
        ctx = contextvars.copy_context()
        ctx.run(var.set, "from-ctx")
        seen: list[tuple[str, str]] = []
        loop.call_soon_threadsafe(
            lambda label: seen.append((label, var.get())), "ok", context=ctx
        )
        loop.run_until_complete(asyncio.sleep(0))
        assert seen == [("ok", "from-ctx")]

        # Calls from another thread still hit the original NotImplementedError.
        errors: list[BaseException] = []

        def from_other_thread() -> None:
            try:
                loop.call_soon_threadsafe(lambda: None)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=from_other_thread)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], NotImplementedError)

        # Reject calls when no activation thread is active or after thread migration.
        active_thread_id = None
        with pytest.raises(NotImplementedError):
            loop.call_soon_threadsafe(lambda: None)
        active_thread_id = -1
        with pytest.raises(NotImplementedError):
            loop.call_soon_threadsafe(lambda: None)

        # Eviction marks the workflow loop closed.
        setattr(loop, "_deleting", True)
        assert loop.is_closed() is True
    finally:
        delattr(loop, "is_closed")
        loop.close()


def test_workflow_thread_callbacks_skips_loops_without_get_thread_id() -> None:
    loop = asyncio.new_event_loop()
    try:
        orig_cb = loop.call_soon_threadsafe
        _support_workflow_thread_callbacks(loop)
        assert loop.call_soon_threadsafe == orig_cb
        assert loop.is_closed() is False
    finally:
        loop.close()
