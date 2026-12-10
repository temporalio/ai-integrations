"""Workflow-local streams use the same durable model Activity with callbacks."""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest

from temporalio.contrib.workflow_streams import WorkflowStreamClient
from temporalio.deepagents import TopicPublisher
from temporalio.testing import WorkflowEnvironment

pytest.importorskip("langchain_core")

from temporalio import workflow  # noqa: E402
from temporalio.worker import Replayer, Worker  # noqa: E402
from tests.helpers.deepagents import count_scheduled_activities  # noqa: E402

with workflow.unsafe.imports_passed_through():
    from langchain_core.messages import HumanMessage

    from temporalio.contrib.workflow_streams import WorkflowStream
    from temporalio.deepagents import DeepAgentsPlugin, TemporalModel
    from temporalio.deepagents.testing import mock_model_provider

INVOKE_MODEL = "deepagents.invoke_model"


@workflow.defn
class StreamWorkflow:
    def __init__(self) -> None:
        self.stream = WorkflowStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        model = TemporalModel(model="fake:model")
        parts: list[str] = []
        async for chunk in model.astream([HumanMessage(content=prompt)]):
            parts.append(str(chunk.content))
        return "".join(parts)


@pytest.mark.asyncio
async def test_stream_chunks_published(env: WorkflowEnvironment) -> None:
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(["Streamed answer."]),
        callbacks=[TopicPublisher("da-stream-topic")],
        model_activity_options={"start_to_close_timeout": timedelta(seconds=30)},
    )
    async with Worker(
        env.client,
        task_queue="da-stream",
        workflows=[StreamWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            StreamWorkflow.run,
            "stream please",
            id=f"da-stream-{uuid.uuid4()}",
            task_queue="da-stream",
        )
        out = await handle.result()
        stream = WorkflowStreamClient.create(env.client, handle.id)
        events = [item.data async for item in stream.subscribe("da-stream-topic")]

    assert "Streamed answer." in out
    assert events[0]["event"] == "model_start"
    assert events[-1]["event"] == "model_end"
    counts = await count_scheduled_activities(handle)
    assert counts[INVOKE_MODEL] == 1, counts


@pytest.mark.asyncio
async def test_batch_interval_coalesces(env: WorkflowEnvironment) -> None:
    # A custom batch interval is threaded into the streaming activity that
    # coalesces chunks; streaming still returns the aggregated message.
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(["Batched."]),
        callbacks=[TopicPublisher("da-batch-topic")],
        streaming_batch_interval=timedelta(milliseconds=500),
    )
    assert plugin._activities._streaming_batch_interval == timedelta(milliseconds=500)

    async with Worker(
        env.client,
        task_queue="da-batch",
        workflows=[StreamWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            StreamWorkflow.run,
            "batch please",
            id=f"da-batch-{uuid.uuid4()}",
            task_queue="da-batch",
        )
        out = await handle.result()

    assert "Batched." in out
    counts = await count_scheduled_activities(handle)
    assert counts[INVOKE_MODEL] == 1, counts


@pytest.mark.asyncio
async def test_legacy_stream_dispatch_and_payload_replay(
    env: WorkflowEnvironment,
) -> None:
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(["Legacy reply."]),
        streaming_topic="legacy-chunks",
    )
    queue = str(uuid.uuid4())
    async with Worker(
        env.client, task_queue=queue, workflows=[StreamWorkflow], plugins=[plugin]
    ):
        handle = await env.client.start_workflow(
            StreamWorkflow.run, "stream", id=str(uuid.uuid4()), task_queue=queue
        )
        assert await handle.result() == "Legacy reply."
        stream = WorkflowStreamClient.create(env.client, handle.id)
        from langchain_core.load import load

        chunks = [
            load(item.data, allowed_objects="messages")
            async for item in stream.subscribe("legacy-chunks")
        ]
        assert "".join(chunk.text for chunk in chunks) == "Legacy reply."
        history = await handle.fetch_history()

    counts = await count_scheduled_activities(handle)
    assert counts["deepagents.invoke_model_streaming"] == 1
    assert counts[INVOKE_MODEL] == 0
    await Replayer(workflows=[StreamWorkflow], plugins=[plugin]).replay_workflow(
        history
    )
