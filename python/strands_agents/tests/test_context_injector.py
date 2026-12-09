from collections.abc import AsyncIterable
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from strands import Agent, tool
from strands.models import ModelCapabilities, ModelInfo
from strands.types.content import Messages
from strands.types.streaming import StreamEvent
from strands.vended_plugins.context_injector import ContextInjector

from temporalio import workflow
from temporalio.client import Client
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.worker import Worker
from tests.mock_model import MockModel

_CONTEXT = "Today is December 9."
_QUESTIONS = ("When is my trip?", "How many days away is it?")


@tool
def trip_date() -> str:
    """Return the trip date."""
    return "December 12"


class RecordingModel(MockModel):
    def __init__(self, temporary_messages: bool) -> None:
        super().__init__([{"name": "trip_date", "input": {}}, "December 12", "3 days"])
        self.temporary_messages = temporary_messages
        self.calls: list[tuple[Messages, int | None]] = []

    @property
    def model_info(self) -> ModelInfo:
        info = super().model_info
        if self.temporary_messages:
            capabilities: dict[str, Any] = {"temporary_messages": True}
            return replace(
                info, capabilities=replace(info.capabilities, **capabilities)
            )
        return info

    async def stream(
        self, messages: Messages, *args: Any, **kwargs: Any
    ) -> AsyncIterable[StreamEvent]:
        self.calls.append((deepcopy(messages), kwargs.get("dynamic_trailing_blocks")))
        async for event in super().stream(messages, *args, **kwargs):
            yield event


@workflow.defn
class ContextInjectorWorkflow:
    @workflow.run
    async def run(self, streaming: bool) -> None:
        agent = TemporalAgent(
            model="recording",
            tools=[trip_date],
            plugins=[ContextInjector(lambda _: _CONTEXT)],
            start_to_close_timeout=timedelta(seconds=15),
            streaming_topic="events" if streaming else None,
        )
        for question in _QUESTIONS:
            await agent.invoke_async(question)


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(
    "temporary_messages",
    [
        pytest.param(False, id="cache_hint"),
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not hasattr(ModelCapabilities, "temporary_messages"),
                reason="temporary messages require Strands 1.65.0 or later",
            ),
            id="temporary_messages",
        ),
    ],
)
async def test_context_injector_matches_plain_strands(
    client: Client, streaming: bool, temporary_messages: bool
) -> None:
    native_model = RecordingModel(temporary_messages)
    agent = Agent(
        model=native_model,
        tools=[trip_date],
        plugins=[ContextInjector(lambda _: _CONTEXT)],
    )
    for question in _QUESTIONS:
        await agent.invoke_async(question)

    worker_model = RecordingModel(temporary_messages)
    plugin = StrandsPlugin(models={"recording": lambda: worker_model})
    task_queue = f"test_context_injector-{uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ContextInjectorWorkflow],
        plugins=[plugin],
    ):
        await client.execute_workflow(
            ContextInjectorWorkflow.run, streaming, id=task_queue, task_queue=task_queue
        )

    assert worker_model.calls == native_model.calls
    first, after_tool, second_turn = worker_model.calls
    if temporary_messages:
        first_messages, _ = first
        after_tool_messages, _ = after_tool
        second_turn_messages, _ = second_turn
        assert {
            "injected": {"text": _CONTEXT, "source": "strands:context-injector"}
        } in first_messages[0]["content"]
        assert after_tool_messages[: len(first_messages)] == first_messages
        assert second_turn_messages[: len(after_tool_messages)] == after_tool_messages
    else:
        assert [first[1], after_tool[1], second_turn[1]] == [1, None, 1]
