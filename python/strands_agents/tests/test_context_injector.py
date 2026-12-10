import asyncio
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
from temporalio.client import Client, WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.contrib.workflow_streams import WorkflowStream, WorkflowStreamClient
from temporalio.converter import DataConverter
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.strands_agents._model_activity import (
    ModelActivity,
    _ModelConfig,
    _ModelConfigInput,
)
from temporalio.worker import Replayer, Worker
from tests.common import get_activities, load_history
from tests.mock_model import MockModel

_CONTEXT = "Today is December 9."
_QUESTIONS = ("When is my trip?", "How many days away is it?")
_REQUIRES_TEMPORARY_MESSAGES = pytest.mark.skipif(
    not hasattr(ModelCapabilities, "temporary_messages"),
    reason="temporary messages require Strands 1.65.0 or later",
)


@tool
def trip_date() -> str:
    """Return the trip date."""
    return "December 12"


class RecordingModel(MockModel):
    def __init__(self, temporary_messages: bool, *, stateful: bool = False) -> None:
        super().__init__([{"name": "trip_date", "input": {}}, "December 12", "3 days"])
        self.temporary_messages = temporary_messages
        self._stateful = stateful
        self.calls: list[tuple[Messages, int | None]] = []
        self.previous_call_counts: list[int] = []

    @property
    def stateful(self) -> bool:
        return self._stateful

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
        model_state: dict[str, int] | None = kwargs.get("model_state")
        if self.stateful and model_state is not None:
            previous_calls = model_state.get("calls", 0)
            self.previous_call_counts.append(previous_calls)
            model_state["calls"] = previous_calls + 1
        async for event in super().stream(messages, *args, **kwargs):
            yield event


@workflow.defn
class ContextInjectorWorkflow:
    @workflow.init
    def __init__(self, streaming: bool) -> None:
        self.stream = WorkflowStream() if streaming else None

    @workflow.run
    async def run(self, streaming: bool) -> None:
        agent = TemporalAgent(
            model="recording",
            tools=[trip_date],
            plugins=[ContextInjector(lambda _: _CONTEXT)],
            start_to_close_timeout=timedelta(seconds=15),
            retry_policy=RetryPolicy(maximum_attempts=1),
            streaming_topic="events" if streaming else None,
        )
        for question in _QUESTIONS:
            await agent.invoke_async(question)


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(
    ("temporary_messages", "stateful"),
    [
        pytest.param(False, False, id="cache_hint"),
        pytest.param(
            True,
            False,
            marks=_REQUIRES_TEMPORARY_MESSAGES,
            id="temporary_messages",
        ),
        pytest.param(
            True,
            True,
            marks=_REQUIRES_TEMPORARY_MESSAGES,
            id="stateful_temporary_messages",
        ),
    ],
)
async def test_context_injector_matches_plain_strands(
    client: Client, streaming: bool, temporary_messages: bool, stateful: bool
) -> None:
    native_model = RecordingModel(temporary_messages, stateful=stateful)
    agent = Agent(
        model=native_model,
        tools=[trip_date],
        plugins=[ContextInjector(lambda _: _CONTEXT)],
    )
    for question in _QUESTIONS:
        await agent.invoke_async(question)

    worker_model = RecordingModel(temporary_messages, stateful=stateful)
    plugin = StrandsPlugin(models={"recording": lambda: worker_model})
    task_queue = f"test_context_injector-{uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ContextInjectorWorkflow],
        plugins=[plugin],
    ):
        handle = await client.start_workflow(
            ContextInjectorWorkflow.run, streaming, id=task_queue, task_queue=task_queue
        )
        await handle.result()
        if streaming:
            stream = WorkflowStreamClient.create(client, handle.id)
            async with asyncio.timeout(10):
                events = [
                    item.data
                    async for item in stream.subscribe(
                        "events", result_type=StreamEvent
                    )
                ]
            assert [
                event["messageStop"].get("stopReason")
                for event in events
                if "messageStop" in event
            ] == ["tool_use", "end_turn", "end_turn"]

    if temporary_messages:
        assert (
            get_activities(await handle.fetch_history()).count(
                "strands_invoke_model_with_injected_context"
            )
            == 3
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
        if stateful:
            assert worker_model.previous_call_counts == [0, 1, 2]
        else:
            assert (
                second_turn_messages[: len(after_tool_messages)] == after_tool_messages
            )
    else:
        assert [first[1], after_tool[1], second_turn[1]] == [1, None, 1]


async def test_replay_pre_capability_context_injector() -> None:
    # Recorded with the pre-change adapter and Strands 1.63.0.
    history = load_history("legacy_context_injector")
    await Replayer(
        workflows=[ContextInjectorWorkflow],
        plugins=[StrandsPlugin(models={"recording": lambda: RecordingModel(False)})],
    ).replay_workflow(history)


@_REQUIRES_TEMPORARY_MESSAGES
@pytest.mark.parametrize(
    "converter",
    [DataConverter.default, pydantic_data_converter],
    ids=["json", "pydantic"],
)
async def test_model_config_records_only_requested_capabilities(
    converter: DataConverter,
) -> None:
    class NewerModel(RecordingModel):
        @property
        def model_info(self) -> ModelInfo:
            info = super().model_info
            # Simulate a caching mode added by a newer Activity Worker's Strands.
            capabilities: dict[str, Any] = {"prompt_caching": "future_caching_mode"}
            return replace(
                info, capabilities=replace(info.capabilities, **capabilities)
            )

    config = ModelActivity({"recording": lambda: NewerModel(True)})
    payloads = await converter.encode([{"model_name": "recording"}])
    (legacy_request,) = await converter.decode(payloads, [_ModelConfigInput])
    assert (await config.get_model_config(legacy_request)).capabilities is None

    # A 1.63 Workflow neither requests nor records the temporary-message flag.
    request = _ModelConfigInput(
        model_name="recording",
        capability_names=["prompt_caching", "forced_tool_choice"],
    )
    payloads = await converter.encode([request])
    (decoded_request,) = await converter.decode(payloads, [_ModelConfigInput])
    result = await config.get_model_config(decoded_request)
    payloads = await converter.encode([result])
    (decoded_result,) = await converter.decode(payloads, [_ModelConfig])
    assert decoded_result.capabilities == {
        "prompt_caching": None,
        "forced_tool_choice": None,
    }

    request.capability_names.append("temporary_messages")
    capabilities = (await config.get_model_config(request)).capabilities
    assert capabilities is not None
    assert capabilities["temporary_messages"] is True


@_REQUIRES_TEMPORARY_MESSAGES
@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(
    ("upgraded", "error_type", "error_message"),
    [
        pytest.param(
            False,
            "NotFoundError",
            "is not registered on this worker",
            id="legacy_worker",
        ),
        pytest.param(
            True,
            "StrandsTemporaryMessagesUnsupported",
            "Worker model 'recording' does not support temporary messages",
            id="incompatible_model",
        ),
    ],
)
async def test_injected_context_requires_compatible_model_activity(
    client: Client, streaming: bool, upgraded: bool, error_type: str, error_message: str
) -> None:
    config = ModelActivity({"recording": lambda: RecordingModel(True)})
    worker_model = RecordingModel(False)
    invoke = ModelActivity({"recording": lambda: worker_model})
    # The config result comes from the upgraded deployment. The model Activity
    # sees only the Activity types registered by the model Worker's version.
    activities = (
        [invoke.invoke_model_with_injected_context]
        if upgraded
        else [invoke.invoke_model, invoke.invoke_model_streaming]
    )
    task_queue = f"test_incompatible_context_model-{uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ContextInjectorWorkflow],
        activities=[config.get_model_config, *activities],
        plugins=[StrandsPlugin(models={})],
    ):
        with pytest.raises(WorkflowFailureError) as error:
            await client.execute_workflow(
                ContextInjectorWorkflow.run,
                streaming,
                id=task_queue,
                task_queue=task_queue,
            )

    activity_error = error.value.cause
    assert isinstance(activity_error, ActivityError)
    assert activity_error.activity_type == "strands_invoke_model_with_injected_context"
    cause = activity_error.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == error_type
    assert error_message in cause.message
    assert not cause.non_retryable
    assert not worker_model.calls
