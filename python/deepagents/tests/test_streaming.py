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
from temporalio.worker import Worker  # noqa: E402
from tests.helpers.deepagents import (  # noqa: E402
    count_scheduled_activities,
    scheduled_attributes,
)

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
    # A streamed model call is the same invoke_model Activity, so it gets the
    # default heartbeat timeout too (10 s, under the 30 s start-to-close).
    attrs = await scheduled_attributes(handle, INVOKE_MODEL)
    assert attrs.heartbeat_timeout.ToTimedelta() == timedelta(seconds=10)
    assert attrs.start_to_close_timeout.ToTimedelta() == timedelta(seconds=30)


@pytest.mark.asyncio
async def test_batch_interval_coalesces(env: WorkflowEnvironment) -> None:
    # A custom batch interval configures event delivery from the model
    # Activity. The model still returns the completed response.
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
