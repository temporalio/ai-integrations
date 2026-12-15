"""A model Activity that fails or is cancelled after a tool call ends the turn.

After a tool call, Strands runs the next model call inside the last event-loop
cycle and wraps its errors in ``EventLoopException``, which only fails the
Workflow Task, on every attempt. ``TemporalAgent`` raises the model Activity's
``ActivityError`` in its place, as in the first cycle.
"""

import asyncio
from collections.abc import AsyncIterable
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from strands import tool
from strands.types.exceptions import EventLoopException
from strands.types.streaming import StreamEvent

import temporalio.worker
from temporalio import activity, workflow
from temporalio.api.enums.v1 import EventType
from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowFailureError,
    WorkflowHandle,
)
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError, CancelledError
from temporalio.strands_agents import StrandsPlugin, TemporalAgent, _temporal_agent
from temporalio.worker import Replayer, Worker
from temporalio.workflow import ActivityCancellationType
from tests.common import get_activities, load_history
from tests.mock_model import MockModel
from tests.test_structured_output import assert_eventually


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


ADD_ONE_AND_TWO = {"name": "add", "input": {"a": 1, "b": 2}}


class FailingModel(MockModel):
    """Answers from its script, then fails every later call for good."""

    def __init__(self, responses: list[str | dict[str, Any]]) -> None:
        super().__init__(responses)
        self.failed = 0

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterable[StreamEvent]:
        if not self._responses:
            self.failed += 1
            raise ApplicationError(
                "invalid api key", type="AuthenticationError", non_retryable=True
            )
        async for event in super().stream(*args, **kwargs):
            yield event


class BlockingModel(MockModel):
    """Answers from its script, then blocks until its Activity is cancelled."""

    def __init__(self, responses: list[str | dict[str, Any]]) -> None:
        super().__init__(responses)
        self.blocked = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterable[StreamEvent]:
        if not self._responses:
            self.blocked.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        async for event in super().stream(*args, **kwargs):
            yield event


def _agent(
    cancellation_type: ActivityCancellationType = ActivityCancellationType.TRY_CANCEL,
) -> TemporalAgent:
    return TemporalAgent(
        model="mock",
        tools=[add],
        start_to_close_timeout=timedelta(seconds=15),
        heartbeat_timeout=timedelta(seconds=1),
        retry_policy=RetryPolicy(maximum_attempts=1),
        cancellation_type=cancellation_type,
    )


@workflow.defn
class ModelErrorWorkflow:
    @workflow.run
    async def run(self, cancellation_type: ActivityCancellationType) -> str:
        return str(await _agent(cancellation_type).invoke_async("What is 1 + 2?"))


@activity.defn
async def fallback_answer() -> str:
    """Stand in for the agent's answer."""
    return "fallback"


@workflow.defn
class ModelErrorFallbackWorkflow:
    """Workflow code written for earlier versions, which raised EventLoopException."""

    @workflow.run
    async def run(self) -> str:
        try:
            return str(await _agent().invoke_async("What is 1 + 2?"))
        except EventLoopException:
            return await workflow.execute_activity(
                fallback_answer, start_to_close_timeout=timedelta(seconds=10)
            )


def _workflow_task_failures(history: Any) -> int:
    return sum(
        event.event_type == EventType.EVENT_TYPE_WORKFLOW_TASK_FAILED
        for event in history.events
    )


@pytest.mark.parametrize("tool_first", [False, True], ids=["first", "after_tool"])
async def test_failed_model_call_fails_workflow(client: Client, tool_first: bool):
    """A model call that fails for good fails the Workflow, after a tool call too."""
    model = FailingModel([ADD_ONE_AND_TWO] if tool_first else [])
    plugin = StrandsPlugin(models={"mock": lambda: model})
    task_queue = f"test_failed_model_call-{uuid4()}"

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ModelErrorWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await client.start_workflow(
            ModelErrorWorkflow.run,
            ActivityCancellationType.TRY_CANCEL,
            id=f"test_failed_model_call_{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        with pytest.raises(WorkflowFailureError) as err:
            await asyncio.wait_for(handle.result(), 10)

    cause = err.value.cause
    assert isinstance(cause, ActivityError)
    assert isinstance(cause.cause, ApplicationError)
    assert cause.cause.type == "AuthenticationError"
    assert model.failed == 1

    history = await handle.fetch_history()
    assert _workflow_task_failures(history) == 0
    assert get_activities(history) == [
        "strands_get_model_config",
        *(["invoke_model"] if tool_first else []),
        "invoke_model",
    ]
    await Replayer(workflows=[ModelErrorWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


@pytest.mark.parametrize(
    "cancellation_type",
    list(ActivityCancellationType),
    ids=lambda value: value.name.lower(),
)
async def test_cancel_during_model_call_after_tool_cancels_workflow(
    client: Client, cancellation_type: ActivityCancellationType
):
    """Cancelling the Workflow during the model call after a tool call cancels it."""
    model = BlockingModel([ADD_ONE_AND_TWO])
    plugin = StrandsPlugin(models={"mock": lambda: model})
    task_queue = f"test_cancel_model_call_after_tool-{uuid4()}"

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ModelErrorWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
        graceful_shutdown_timeout=timedelta(seconds=5),
    ):
        handle = await client.start_workflow(
            ModelErrorWorkflow.run,
            cancellation_type,
            id=f"test_cancel_model_call_after_tool_{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        try:
            await asyncio.wait_for(model.blocked.wait(), 10)
            await handle.cancel()
            with pytest.raises(WorkflowFailureError) as err:
                await asyncio.wait_for(handle.result(), 10)
            assert isinstance(err.value.cause, CancelledError)
            assert (await handle.describe()).status == WorkflowExecutionStatus.CANCELED
            if cancellation_type != ActivityCancellationType.ABANDON:
                await asyncio.wait_for(model.cancelled.wait(), 5)
        finally:
            if (await handle.describe()).status == WorkflowExecutionStatus.RUNNING:
                await handle.terminate("Cancellation test finished")

    history = await handle.fetch_history()
    assert _workflow_task_failures(history) == 0
    assert get_activities(history) == [
        "strands_get_model_config",
        "invoke_model",
        "invoke_model",
    ]
    await Replayer(workflows=[ModelErrorWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


# Recorded on main at 165fe93, before this change, against a local dev server;
# only the worker identity and task queue names were normalized. The model calls
# add, then fails with a non-retryable AuthenticationError; the Workflow catches
# the EventLoopException and runs fallback_answer.


async def test_replays_history_that_caught_event_loop_exception():
    """A run that started before the change still gets EventLoopException on replay."""
    history = load_history("legacy_model_error_after_tool_fallback")
    assert get_activities(history) == [
        "strands_get_model_config",
        "invoke_model",
        "invoke_model",
        "fallback_answer",
    ]
    await Replayer(
        workflows=[ModelErrorFallbackWorkflow], plugins=[StrandsPlugin(models={})]
    ).replay_workflow(history)


class _EscapedExceptionRecorder(temporalio.worker.Interceptor):
    """Records the exceptions that escape the Workflow's run method on this Worker."""

    def __init__(self) -> None:
        self.escaped: list[BaseException] = []

    def workflow_interceptor_class(
        self, input: temporalio.worker.WorkflowInterceptorClassInput
    ) -> type[temporalio.worker.WorkflowInboundInterceptor]:
        escaped = self.escaped

        class _Inbound(temporalio.worker.WorkflowInboundInterceptor):
            async def execute_workflow(
                self, input: temporalio.worker.ExecuteWorkflowInput
            ) -> Any:
                try:
                    return await self.next.execute_workflow(input)
                except BaseException as e:
                    escaped.append(e)
                    raise

        return _Inbound


async def test_upgrade_keeps_failing_workflow_task_of_earlier_run(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """A run whose Workflow Task was failing before the upgrade keeps failing it.

    As for the other agent-loop errors, the run keeps the behavior of the version
    that started its invocation, so a Workflow code fix can still recover it.
    """
    task_queue = f"test_model_error_upgrade-{uuid4()}"
    plugin = StrandsPlugin(models={"mock": lambda: FailingModel([ADD_ONE_AND_TWO])})

    async def pending_workflow_task_attempt(handle: WorkflowHandle) -> int:
        description = await handle.describe()
        assert description.status == WorkflowExecutionStatus.RUNNING
        return description.raw_description.pending_workflow_task.attempt

    with monkeypatch.context() as m:
        # A Worker from before the patch never records its marker.
        m.setattr(_temporal_agent, "_activity_errors_end_turn", lambda: False)
        async with Worker(
            client,
            task_queue=task_queue,
            workflows=[ModelErrorWorkflow],
            plugins=[plugin],
            max_cached_workflows=0,
        ):
            handle = await client.start_workflow(
                ModelErrorWorkflow.run,
                ActivityCancellationType.TRY_CANCEL,
                id=f"test_model_error_upgrade_{uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=60),
            )

            async def failed_once() -> int:
                attempt = await pending_workflow_task_attempt(handle)
                assert attempt >= 2
                return attempt

            old_attempt = await assert_eventually(failed_once)

    recorder = _EscapedExceptionRecorder()
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[ModelErrorWorkflow],
        plugins=[plugin],
        interceptors=[recorder],
        max_cached_workflows=0,
    ):

        async def failed_on_upgraded_worker() -> None:
            assert any(isinstance(e, EventLoopException) for e in recorder.escaped)
            assert not any(isinstance(e, ActivityError) for e in recorder.escaped)
            assert await pending_workflow_task_attempt(handle) > old_attempt

        await assert_eventually(
            failed_on_upgraded_worker, timeout=timedelta(seconds=20)
        )
    await handle.terminate()
