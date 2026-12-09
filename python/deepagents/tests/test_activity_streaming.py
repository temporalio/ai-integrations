"""Tests for Activity-side events and legacy stream compatibility."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    GenericFakeChatModel,
)
from langchain_core.load import dumpd, load
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langsmith import Client as LangSmithClient
from langsmith import RunTree, tracing_context

from temporalio import workflow
from temporalio.client import WorkflowExecutionStatus
from temporalio.contrib.workflow_streams import WorkflowStream, WorkflowStreamClient
from temporalio.deepagents._activity import (
    DeepAgentActivities,
    ModelActivityInput,
    ToolActivityInput,
)
from temporalio.deepagents._tools import get_registered_tool
from temporalio.testing import ActivityEnvironment, WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from tests.helpers.deepagents import count_scheduled_activities

with workflow.unsafe.imports_passed_through():
    from langchain_core.messages import AIMessage, HumanMessage

    from temporalio.deepagents import DeepAgentsPlugin, TemporalModel
    from tests.helpers.activity_streaming import (
        release_tool,
        tool_finished,
        uppercase_tool,
    )


release_model = asyncio.Event()
TIMEOUT = timedelta(seconds=15)
MODEL_RUN_ID = UUID(int=41)
TOOL_RUN_ID = UUID(int=42)


class RunStarts(BaseCallbackHandler):
    def __init__(self) -> None:
        self.run_ids: list[UUID] = []

    def on_chat_model_start(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        self.run_ids.append(run_id)

    def on_tool_start(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        self.run_ids.append(run_id)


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
            yield chunk
            if first:
                first = False
                await release_model.wait()


@workflow.defn
class OrdinaryCalls:
    def __init__(self) -> None:
        self.stream = WorkflowStream()

    @workflow.run
    async def run(self) -> str:
        model = TemporalModel(model="fake:model")
        reply = await model.ainvoke(
            [HumanMessage(content="test")],
            config={"run_name": "activity-model", "run_id": MODEL_RUN_ID},
        )
        assert type(reply) is AIMessage
        return str(
            await uppercase_tool.ainvoke(
                {"value": reply.text},
                config={"run_name": "activity-tool", "run_id": TOOL_RUN_ID},
            )
        )


@workflow.defn
class LegacyChunks:
    def __init__(self) -> None:
        self.stream = WorkflowStream()
        self.acked = False

    @workflow.signal
    def ack(self) -> None:
        self.acked = True

    @workflow.run
    async def run(self) -> str:
        model = TemporalModel(model="fake:model")
        chunks = [
            chunk.text async for chunk in model.astream([HumanMessage(content="test")])
        ]
        await workflow.wait_condition(lambda: self.acked)
        return "".join(chunks)


async def test_ordinary_calls_stream_from_activities(
    env: WorkflowEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    release_model.clear()
    release_tool.clear()
    tool_finished.clear()
    baseline = DeepAgentsPlugin(
        model_provider=lambda _: FakeListChatModel(responses=["ab"])
    )
    queue = str(uuid4())
    release_tool.set()
    async with Worker(
        env.client, task_queue=queue, workflows=[OrdinaryCalls], plugins=[baseline]
    ):
        before = await env.client.start_workflow(
            OrdinaryCalls.run, id=str(uuid4()), task_queue=queue
        )
        assert await asyncio.wait_for(before.result(), 8) == "AB"
        before_history = await before.fetch_history()
    release_tool.clear()
    tool_finished.clear()

    starts = RunStarts()
    tool = get_registered_tool(uppercase_tool.name)
    assert tool is not None
    monkeypatch.setattr(tool, "callbacks", [starts])
    plugin = DeepAgentsPlugin(
        model_provider=lambda _: GatedModel(responses=["ab"], callbacks=[starts]),
        stream_events_topic="events",
        streaming_batch_interval=timedelta(milliseconds=10),
        model_activity_options={"start_to_close_timeout": TIMEOUT},
    )
    queue = str(uuid4())
    async with Worker(
        env.client, task_queue=queue, workflows=[OrdinaryCalls], plugins=[plugin]
    ):
        handle = await env.client.start_workflow(
            OrdinaryCalls.run, id=str(uuid4()), task_queue=queue
        )
        topic = WorkflowStreamClient.create(env.client, handle.id).topic(
            "events", type=dict
        )
        events: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(5):
                async for item in topic.subscribe(
                    from_offset=0, poll_cooldown=timedelta(milliseconds=10)
                ):
                    event = item.data
                    events.append(event)
                    if event.get("text") == "a":
                        assert not release_model.is_set()
                        release_model.set()
                    if event["event"] == "on_tool_start":
                        assert not tool_finished.is_set()
                        release_tool.set()
                    if event["event"] == "on_tool_end":
                        break
            assert await asyncio.wait_for(handle.result(), 8) == "AB"
            assert [event["event"] for event in events] == [
                "on_chat_model_start",
                "on_chat_model_stream",
                "on_chat_model_stream",
                "on_chat_model_end",
                "on_tool_start",
                "on_tool_end",
            ]
            assert [event["text"] for event in events if "text" in event] == ["a", "b"]
            assert [event["name"] for event in events[:4]] == ["activity-model"] * 4
            assert [event["name"] for event in events[4:]] == ["activity-tool"] * 2
            assert starts.run_ids == [MODEL_RUN_ID, TOOL_RUN_ID]
            counts = await count_scheduled_activities(handle)
            assert counts["deepagents.invoke_model"] == 1
            assert counts["deepagents.invoke_model_streaming"] == 0
            assert counts["deepagents.invoke_tool"] == 1

            replayer = Replayer(workflows=[OrdinaryCalls], plugins=[plugin])
            await replayer.replay_workflow(before_history)
            await replayer.replay_workflow(await handle.fetch_history())
        finally:
            release_model.set()
            release_tool.set()
            if (await handle.describe()).status == WorkflowExecutionStatus.RUNNING:
                await handle.terminate()


async def test_existing_chunk_subscribers_still_decode(
    env: WorkflowEnvironment,
) -> None:
    plugin = DeepAgentsPlugin(
        model_provider=lambda _: FakeListChatModel(responses=["ab"]),
        streaming_topic="legacy",
        stream_events_topic="events",
        streaming_batch_interval=timedelta(milliseconds=10),
    )
    queue = str(uuid4())
    async with Worker(
        env.client, task_queue=queue, workflows=[LegacyChunks], plugins=[plugin]
    ):
        handle = await env.client.start_workflow(
            LegacyChunks.run, id=str(uuid4()), task_queue=queue
        )
        topic = WorkflowStreamClient.create(env.client, handle.id).topic(
            "legacy", type=dict
        )
        chunks: list[str] = []
        async with asyncio.timeout(5):
            async for item in topic.subscribe(
                from_offset=0, poll_cooldown=timedelta(milliseconds=10)
            ):
                chunk = load(item.data, allowed_objects="messages")
                assert isinstance(chunk, AIMessageChunk)
                chunks.append(chunk.text)
                if "".join(chunks) == "ab":
                    break
        await handle.signal(LegacyChunks.ack)
        assert await asyncio.wait_for(handle.result(), 8) == "ab"


@pytest.fixture
def published_events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    class Topic:
        publish = events.append

    class Client:
        def topic(self, name: str) -> Topic:
            assert name == "events"
            return Topic()

    @asynccontextmanager
    async def open_stream(**_: Any) -> AsyncGenerator[Client, None]:
        yield Client()

    monkeypatch.setattr(WorkflowStreamClient, "from_within_activity", open_stream)
    return events


async def test_traced_tool_returns_its_result(
    published_events: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()
    gate.set()
    monkeypatch.setattr("tests.helpers.activity_streaming.release_tool", gate)
    activities = DeepAgentActivities(stream_events_topic="events")
    input = ToolActivityInput(
        tool_name=uppercase_tool.name, tool_call_id="call", args={"value": "ab"}
    )
    client = LangSmithClient(api_url="http://localhost:1", auto_batch_tracing=False)
    monkeypatch.setattr(LangSmithClient, "create_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(LangSmithClient, "update_run", lambda *args, **kwargs: None)
    with tracing_context(
        parent=RunTree(name="activity", ls_client=client), client=client
    ):
        result = await ActivityEnvironment().run(activities.invoke_tool, input)

    assert load(result.message, allowed_objects="messages").content == "AB"
    assert [event["event"] for event in published_events] == [
        "on_tool_start",
        "on_tool_end",
    ]


async def test_event_streaming_uses_the_existing_model_cache(
    published_events: list[dict[str, Any]],
) -> None:
    replies: Iterator[AIMessage | str] = iter(
        [
            AIMessage(
                content="cached",
                usage_metadata={
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                },
            ),
            "extra request",
        ]
    )
    model = GenericFakeChatModel(messages=replies, cache=InMemoryCache())
    baseline = DeepAgentActivities(model_provider=lambda _: model)
    streaming = DeepAgentActivities(
        model_provider=lambda _: model, stream_events_topic="events"
    )
    input = ModelActivityInput(
        model_name="fake:model", messages=[dumpd(HumanMessage(content="test"))]
    )
    env = ActivityEnvironment()
    expected = await env.run(baseline.invoke_model, input)
    result = await env.run(streaming.invoke_model, input)

    assert (
        load(result.message, allowed_objects="messages").content
        == load(expected.message, allowed_objects="messages").content
        == "cached"
    )
    assert next(replies) == "extra request"
    assert [event["event"] for event in published_events] == [
        "on_chat_model_start",
        "on_chat_model_end",
    ]
