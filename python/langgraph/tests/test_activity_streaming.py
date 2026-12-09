import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.graph import START, StateGraph  # pyright: ignore[reportMissingTypeStubs]
from typing_extensions import TypedDict

from temporalio import workflow
from temporalio.client import Client
from temporalio.contrib.workflow_streams import WorkflowStream, WorkflowStreamClient
from temporalio.langgraph import LangGraphPlugin, graph
from temporalio.langgraph._activity import ActivityInput, wrap_activity
from temporalio.worker import Replayer, Worker

active = asyncio.Event()
continue_model = asyncio.Event()
release = asyncio.Event()


class State(TypedDict):
    value: str


@tool
async def uppercase(value: str) -> str:
    """Uppercase the result."""
    return value.upper()


class GatedModel(FakeListChatModel):
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        first = True
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            message = chunk.message.model_copy(
                update={"content": [{"type": "text", "text": chunk.message.text}]}
            )
            yield ChatGenerationChunk(message=message)
            if first:
                first = False
                await continue_model.wait()


async def activity_node(state: State) -> State:
    writer = get_stream_writer()
    writer({"custom": "before model"})
    model = GatedModel(responses=["ab"])
    response = await model.ainvoke(state["value"])
    result = await uppercase.ainvoke({"value": response.text})
    writer({"custom": "after tool"})
    active.set()
    await release.wait()
    return {"value": result}


@workflow.defn
class ActivityStreamingProbe:
    def __init__(self) -> None:
        self.stream = WorkflowStream()
        self.graph = graph("activity-streaming-probe").compile()

    @workflow.run
    async def run(self) -> str:
        result = await self.graph.ainvoke({"value": "hello"})
        return result["value"]


def build_plugin(
    writer_topic: str | None = None, events_topic: str | None = None
) -> LangGraphPlugin:
    builder = StateGraph(State)
    builder.add_node("node", activity_node, metadata={"execute_in": "activity"})
    builder.add_edge(START, "node")
    return LangGraphPlugin(
        graphs={"activity-streaming-probe": builder},
        default_activity_options={"start_to_close_timeout": timedelta(seconds=15)},
        streaming_topic=writer_topic,
        stream_events_topic=events_topic,
        streaming_batch_interval=timedelta(milliseconds=10),
    )


@pytest.mark.parametrize("writer_topic", ["custom", "agent"])
async def test_activity_streams_callbacks_while_running(
    client: Client, writer_topic: str
) -> None:
    before_history = None
    if writer_topic == "custom":
        continue_model.set()
        release.set()
        baseline = build_plugin()
        baseline_queue = str(uuid4())
        async with Worker(
            client,
            workflows=[ActivityStreamingProbe],
            task_queue=baseline_queue,
            plugins=[baseline],
        ):
            before = await client.start_workflow(
                ActivityStreamingProbe.run, id=str(uuid4()), task_queue=baseline_queue
            )
            assert await asyncio.wait_for(before.result(), 8) == "AB"
            before_history = await before.fetch_history()

    active.clear()
    continue_model.clear()
    release.clear()
    plugin = build_plugin(writer_topic=writer_topic, events_topic="agent")
    task_queue = str(uuid4())
    async with Worker(
        client,
        workflows=[ActivityStreamingProbe],
        task_queue=task_queue,
        plugins=[plugin],
    ):
        handle = await client.start_workflow(
            ActivityStreamingProbe.run, id=str(uuid4()), task_queue=task_queue
        )
        try:
            topic = WorkflowStreamClient.create(client, handle.id).topic("agent")
            captured = []
            async with asyncio.timeout(4):
                async for item in topic.subscribe(
                    from_offset=0, poll_cooldown=timedelta(milliseconds=10)
                ):
                    captured.append(item.data)
                    if item.data.get("text") == "a":
                        assert not active.is_set()
                        continue_model.set()
                    if writer_topic == "agent":
                        if item.data.get("custom") == "after tool":
                            break
                    elif item.data.get("event") == "on_tool_end":
                        break
            assert not release.is_set()
            writes = [item for item in captured if "custom" in item]
            if writer_topic != "agent":
                custom = WorkflowStreamClient.create(client, handle.id).topic(
                    writer_topic
                )
                async with asyncio.timeout(4):
                    async for item in custom.subscribe(from_offset=0):
                        writes.append(item.data)
                        if item.data.get("custom") == "after tool":
                            break
            assert writes == [{"custom": "before model"}, {"custom": "after tool"}]
            events = [item["event"] for item in captured if "event" in item]
            assert events == [
                "on_chat_model_start",
                "on_chat_model_stream",
                "on_chat_model_stream",
                "on_chat_model_end",
                "on_tool_start",
                "on_tool_end",
            ]
            assert [item["text"] for item in captured if "text" in item] == ["a", "b"]
            release.set()
            assert await asyncio.wait_for(handle.result(), 8) == "AB"
            replayer = Replayer(workflows=[ActivityStreamingProbe], plugins=[plugin])
            if before_history is not None:
                await replayer.replay_workflow(before_history)
            await replayer.replay_workflow(await handle.fetch_history())
        finally:
            continue_model.set()
            release.set()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_event_streaming_preserves_cancelled_and_none_results(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    class Topic:
        def publish(self, value: Any) -> None:
            pytest.fail(f"Unexpected model or tool event: {value!r}")

    class Client:
        def topic(self, name: str) -> Topic:
            assert name == "events"
            return Topic()

    @asynccontextmanager
    async def open_stream(**_: Any) -> AsyncGenerator[Client, None]:
        yield Client()

    monkeypatch.setattr(WorkflowStreamClient, "from_within_activity", open_stream)

    async def node() -> None:
        if cancelled:
            raise asyncio.CancelledError("node cancelled")

    wrapped = wrap_activity(node, stream_events_topic="events")
    input = ActivityInput(args=(), kwargs={}, langgraph_config={})
    if cancelled:
        with pytest.raises(asyncio.CancelledError, match="node cancelled"):
            await wrapped(input)
    else:
        assert (await wrapped(input)).result is None
