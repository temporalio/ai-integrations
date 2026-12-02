"""Every activity of a run rebuilds its Relay scope stack under one root: the first run id."""

from __future__ import annotations

import time
import uuid
from datetime import timedelta
from typing import Any

import nemo_relay
import pytest
from nemo_relay import scope, subscribers

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.nemo_relay import CONTEXT_HEADER, NeMoRelayPlugin
from temporalio.worker import Worker
from tests.helpers.relay import RelayEvents


@activity.defn
async def relay_context() -> dict[str, Any]:
    """Return the Relay propagation context visible inside the activity."""
    ctx = nemo_relay.capture_propagation_context()
    info = activity.info()
    return {
        "root": ctx.root_uuid,
        "parent": ctx.parent_uuid,
        "attempt": info.attempt,
        "traceparent": ctx.traceparent,
        "tracestate": ctx.tracestate,
    }


ATTEMPTS: list[int] = []


@activity.defn
async def count_attempt() -> int:
    """Record the attempt (test double). It sends no heartbeat."""
    ATTEMPTS.append(activity.info().attempt)
    return activity.info().attempt


@workflow.defn
class HeartbeatTimeoutWorkflow:
    @workflow.run
    async def run(self) -> int:
        return await workflow.execute_activity(
            count_attempt,
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=1),
        )


@workflow.defn
class ContextWorkflow:
    @workflow.run
    async def run(self) -> list[dict[str, Any]]:
        first = await workflow.execute_activity(
            relay_context, start_to_close_timeout=timedelta(seconds=10)
        )
        second = await workflow.execute_activity(
            relay_context, start_to_close_timeout=timedelta(seconds=10)
        )
        return [first, second]


@workflow.defn
class ChildContextWorkflow:
    """Reports the context of an activity in this run and in the run after continue-as-new."""

    @workflow.run
    async def run(
        self, rounds: int, seen: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        here = await workflow.execute_activity(
            relay_context, start_to_close_timeout=timedelta(seconds=10)
        )
        if rounds > 0:
            workflow.continue_as_new(args=[rounds - 1, [*seen, here]])
        return [*seen, here]


@workflow.defn
class ParentContextWorkflow:
    @workflow.run
    async def run(self) -> dict[str, Any]:
        return {
            "activity": await workflow.execute_activity(
                relay_context, start_to_close_timeout=timedelta(seconds=10)
            ),
            "local_activity": await workflow.execute_local_activity(
                relay_context, start_to_close_timeout=timedelta(seconds=10)
            ),
            "child": await workflow.execute_child_workflow(
                ChildContextWorkflow.run, args=[1, []]
            ),
        }


def _plugged(client: Client, **kwargs: Any) -> Client:
    config = client.config()
    config["plugins"] = [NeMoRelayPlugin(**kwargs)]
    return Client(**config)


async def test_root_is_first_execution_run_id(
    client: Client, relay_events: RelayEvents
) -> None:
    plugged = _plugged(client)
    task_queue = f"ctx-{uuid.uuid4()}"
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[ContextWorkflow],
        activities=[relay_context],
    ):
        handle = await plugged.start_workflow(
            ContextWorkflow.run, id=f"wf-{uuid.uuid4()}", task_queue=task_queue
        )
        results = await handle.result()
    run_id = (await handle.describe()).run_id
    assert [r["root"] for r in results] == [run_id, run_id]
    # Inside the activity the current scope is the per-attempt RunActivity scope, a child of root.
    assert all(r["parent"] != run_id for r in results)

    await relay_events.flush()
    starts = relay_events.where(category="function", scope_category="start")
    assert [s["name"] for s in starts] == ["RunActivity:relay_context"] * 2
    assert {s["parent_uuid"] for s in starts} == {run_id}
    assert {s["uuid"] for s in starts} == {r["parent"] for r in results}
    meta = starts[0]["metadata"]
    assert meta["temporal.workflow_id"] == handle.id and meta["session.id"] == handle.id
    assert meta["temporal.attempt"] == 1
    assert meta["temporal.task_queue"] == task_queue


async def test_local_activities_child_workflows_and_continue_as_new_share_the_root(
    client: Client,
) -> None:
    plugged = _plugged(client)
    task_queue = f"ctx-{uuid.uuid4()}"
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[ParentContextWorkflow, ChildContextWorkflow],
        activities=[relay_context],
    ):
        handle = await plugged.start_workflow(
            ParentContextWorkflow.run, id=f"wf-{uuid.uuid4()}", task_queue=task_queue
        )
        result = await handle.result()
    run_id = (await handle.describe()).run_id
    assert result["activity"]["root"] == run_id
    assert result["local_activity"]["root"] == run_id
    # The child's first run, then its run after continue-as-new: both in the parent's trajectory.
    assert [step["root"] for step in result["child"]] == [run_id, run_id]


@pytest.mark.parametrize(
    ("agent_activities", "category"),
    [
        (False, "function"),
        (True, "agent"),
        (["relay_context"], "agent"),
        ("relay_context", "agent"),
        (["another_activity"], "function"),
    ],
)
async def test_agent_activities_choose_the_attempt_scope_type(
    client: Client, relay_events: RelayEvents, agent_activities: Any, category: str
) -> None:
    plugged = _plugged(client, agent_activities=agent_activities)
    task_queue = f"ctx-{uuid.uuid4()}"
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[ContextWorkflow],
        activities=[relay_context],
    ):
        handle = await plugged.start_workflow(
            ContextWorkflow.run, id=f"wf-{uuid.uuid4()}", task_queue=task_queue
        )
        await handle.result()

    await relay_events.flush()
    attempts = relay_events.where(
        scope_category="start", name="RunActivity:relay_context"
    )
    assert [a["category"] for a in attempts] == [category, category]


async def test_client_scope_owns_the_run_when_enabled(client: Client) -> None:
    plugged = _plugged(client, propagate_client_context=True)
    task_queue = f"ctx-{uuid.uuid4()}"
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[ContextWorkflow],
        activities=[relay_context],
    ):
        run_scope = scope.push("caller-run", nemo_relay.ScopeType.Agent)
        try:
            handle = await plugged.start_workflow(
                ContextWorkflow.run, id=f"wf-{uuid.uuid4()}", task_queue=task_queue
            )
        finally:
            scope.pop(run_scope)
        results = await handle.result()
    assert {r["root"] for r in results} == {run_scope.uuid}


async def test_the_callers_w3c_trace_reaches_every_activity(client: Client) -> None:
    plugged = _plugged(client, propagate_client_context=True)
    task_queue = f"ctx-{uuid.uuid4()}"
    # The caller is inside a trace that it got from somewhere else. Its trace id is not the
    # Relay root's.
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    inherited = nemo_relay.PropagationContext(
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        1,
        f"00-{trace_id}-b7ad6b7169203331-01",
        "vendor=value",
    )
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[ParentContextWorkflow, ChildContextWorkflow],
        activities=[relay_context],
    ):
        with nemo_relay.use_scope_stack(
            nemo_relay.create_scope_stack_from_propagation(inherited)
        ):
            handle = await plugged.start_workflow(
                ParentContextWorkflow.run,
                id=f"wf-{uuid.uuid4()}",
                task_queue=task_queue,
            )
        result = await handle.result()
    # An activity, a local activity, and a child workflow before and after continue-as-new.
    steps = [result["activity"], result["local_activity"], *result["child"]]
    assert len(steps) == 4
    assert {step["root"] for step in steps} == {inherited.root_uuid}
    assert {step["traceparent"].split("-")[1] for step in steps} == {trace_id}
    assert {step["tracestate"] for step in steps} == {"vendor=value"}


async def test_a_slow_export_does_not_time_out_an_activity_that_is_done(
    client: Client,
) -> None:
    ATTEMPTS.clear()
    slept: list[bool] = []

    def export(event: Any) -> None:
        fields = event.to_dict()
        if (
            not slept
            and fields.get("name") == "RunActivity:count_attempt"
            and fields.get("scope_category") == "end"
        ):
            slept.append(True)
            time.sleep(2.5)

    plugged = _plugged(client)
    task_queue = f"ctx-{uuid.uuid4()}"
    name = f"test-slow-export-{uuid.uuid4()}"
    subscribers.register(name, export)
    try:
        async with Worker(
            plugged,
            task_queue=task_queue,
            workflows=[HeartbeatTimeoutWorkflow],
            activities=[count_attempt],
        ):
            result = await plugged.execute_workflow(
                HeartbeatTimeoutWorkflow.run,
                id=f"wf-{uuid.uuid4()}",
                task_queue=task_queue,
            )
    finally:
        subscribers.deregister(name)
    # The activity was done when the plugin began to wait for Relay's export, which took
    # longer than the heartbeat timeout. The plugin heartbeats during that wait.
    assert result == 1 and ATTEMPTS == [1]


async def test_activities_without_header_are_untouched(client: Client) -> None:
    """A worker with the plugin still runs activities started by a client without it."""
    task_queue = f"ctx-{uuid.uuid4()}"
    plugged = _plugged(client)
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[ContextWorkflow],
        activities=[relay_context],
    ):
        # Start through the plain client: no CONTEXT_HEADER on the workflow start, but the
        # workflow interceptor still mints a root from the run id.
        handle = await client.start_workflow(
            ContextWorkflow.run, id=f"wf-{uuid.uuid4()}", task_queue=task_queue
        )
        results = await handle.result()
    assert results[0]["root"] == (await handle.describe()).run_id
    assert CONTEXT_HEADER  # constant exported
