"""Verify OpenAI Agents Event Groups from Temporal workflow history."""

import asyncio
import json
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import pytest
from agents import (
    Agent,
    AgentOutputSchemaBase,
    Handoff,
    ModelResponse,
    ModelSettings,
    ModelTracing,
    RunConfig,
    Runner,
    Tool,
    TResponseInputItem,
)
from agents.items import TResponseStreamEvent
from openai.types.responses import ResponseCompletedEvent, ResponseFunctionToolCall

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.converter import PayloadConverter
from temporalio.openai_agents import ModelActivityParameters, OpenAIAgentsPlugin
from temporalio.openai_agents.testing import AgentEnvironment
from temporalio.openai_agents.workflow import activity_as_tool
from temporalio.worker import Replayer
from tests.helpers import new_worker
from tests.test_openai_streaming import StreamingTestModel

_TIMEOUT = timedelta(seconds=10)


@activity.defn
async def record_step(step: str) -> str:
    """Return a step identifier to the agent."""
    return step


class EventGroupsModel(StreamingTestModel):
    def tool_calls(
        self, input: str | list[TResponseInputItem]
    ) -> list[ResponseFunctionToolCall]:
        outputs = sum(
            item.get("type") == "function_call_output"
            for item in input
            if isinstance(item, dict)
        )
        steps = {0: ["A", "B"], 2: ["C"]}.get(outputs, [])
        return [
            ResponseFunctionToolCall(
                arguments=json.dumps({"step": step}),
                call_id=f"call-{step}",
                id=f"item-{step}",
                name="record_step",
                type="function_call",
                status="completed",
            )
            for step in steps
        ]

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> ModelResponse:
        response = await super().get_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
        )
        if calls := self.tool_calls(input):
            response.output = list(calls)
        return response

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        async for event in super().stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
        ):
            if isinstance(event, ResponseCompletedEvent) and (
                calls := self.tool_calls(input)
            ):
                event.response.output = list(calls)
            yield event


@workflow.defn
class EventGroupsWorkflow:
    @workflow.run
    async def run(self, streaming: bool, concurrent: bool) -> list[str]:
        async def turn(prompt: str) -> str:
            agent = Agent[None](
                name="Assistant",
                tools=[activity_as_tool(record_step, start_to_close_timeout=_TIMEOUT)],
            )
            config = RunConfig(tracing_disabled=True)
            if streaming:
                result = Runner.run_streamed(agent, prompt, run_config=config)
                async for _ in result.stream_events():
                    pass
                return result.final_output
            return (await Runner.run(agent, prompt, run_config=config)).final_output

        if concurrent:
            results = list(
                await asyncio.gather(turn("First input"), turn("Second input"))
            )
        else:
            results = [await turn("First input"), await turn("Second input")]
        await workflow.execute_activity(
            record_step, "outside", start_to_close_timeout=_TIMEOUT
        )
        return results


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("concurrent", [False, True])
async def test_model_and_tool_event_groups(
    client: Client, streaming: bool, concurrent: bool
) -> None:
    params = ModelActivityParameters(streaming_topic="event-groups")
    async with AgentEnvironment(model=EventGroupsModel(), model_params=params) as env:
        async with new_worker(
            env.applied_on_client(client), EventGroupsWorkflow, activities=[record_step]
        ) as worker:
            handle = await client.start_workflow(
                EventGroupsWorkflow.run,
                args=[streaming, concurrent],
                id=f"openai-event-groups-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == ["Hello world!", "Hello world!"]
            history = await handle.fetch_history()

    converter = PayloadConverter.default
    model_activity = (
        "invoke_model_activity_streaming" if streaming else "invoke_model_activity"
    )
    histories_by_turn: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    model_group_ids: set[str] = set()
    for event in history.events:
        if not event.HasField("activity_task_scheduled_event_attributes"):
            continue
        attributes = event.activity_task_scheduled_event_attributes
        step = (
            converter.from_payload(attributes.input.payloads[0])
            if attributes.activity_type.name == "record_step"
            else attributes.activity_type.name
        )
        if step == "outside":
            assert not event.event_group_markers
            continue

        markers = list(event.event_group_markers)
        assert len(markers) == 2
        turn, model_call = sorted(
            (marker.label for marker in markers),
            key=lambda marker: converter.from_payload(marker.label),
            reverse=True,
        )
        assert converter.from_payload(turn.label).startswith("Turn ")
        assert converter.from_payload(model_call.label).startswith("Model + tools ")
        histories_by_turn[turn.id][model_call.id].append(
            (step, attributes.workflow_task_completed_event_id)
        )
        model_group_ids.add(model_call.id)

    assert len(histories_by_turn) == 2
    assert len(model_group_ids) == 6
    for model_calls in histories_by_turn.values():
        first, second, final = model_calls.values()
        assert first[0][0] == model_activity
        assert {step for step, _ in first[1:]} == {"A", "B"}
        assert len(first) == 3
        # Both parallel tools were scheduled in the same Workflow Task completion.
        assert first[1][1] == first[2][1]
        assert [step for step, _ in second] == [model_activity, "C"]
        assert [step for step, _ in final] == [model_activity]

    await Replayer(
        workflows=[EventGroupsWorkflow],
        plugins=[OpenAIAgentsPlugin(model_params=params)],
    ).replay_workflow(history)
