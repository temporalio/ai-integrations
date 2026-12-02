"""End to end: Relay rejects a governed tool call, Temporal parks the run, a human approves,
the Relay guardrail consults the ledger and lets the re-execution through."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Sequence
from datetime import timedelta
from typing import Any, Literal

import nemo_relay
import pytest
from agents import Agent, ModelResponse, Runner, Usage
from nemo_relay import guardrails, intercepts, subscribers
from openai.types.responses import ResponseFunctionToolCall

from temporalio import activity, workflow
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.common import RawValue, RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.nemo_relay import (
    APPROVE_TOOL_UPDATE,
    RELAY_APPROVAL_REQUIRED,
    RELAY_GUARDRAIL_REJECTED,
    RELAY_REWRITE_UNSUPPORTED,
    TOOL_APPROVALS_QUERY,
    NeMoRelayPlugin,
    PendingToolApproval,
    ToolApprovalDecision,
    ToolApprovalLedger,
    requires_temporal_approval,
)
from temporalio.nemo_relay.workflow import governed_activity_as_tool
from temporalio.openai_agents import ModelActivityParameters, OpenAIAgentsPlugin
from temporalio.openai_agents.testing import (
    ResponseBuilders,
    TestModel,
    TestModelProvider,
)
from temporalio.worker import Worker
from tests.helpers.relay import RelayEvents

TICKET_CALLS: list[dict[str, Any]] = []
DELETED: list[list[str]] = []
DRAINED: list[dict[str, Any]] = []
RESTART_ATTEMPTS: list[int] = []
REBOOTED: list[str] = []
UNGOVERNED_CALLS: list[dict[str, Any]] = []

GOVERNED_OPEN_TICKET = "nemo_relay.governed.open_ticket"
"""The activity type a governed call of ``open_ticket`` is scheduled on."""


@activity.defn
async def open_ticket(node_id: str, reason: str, priority: str) -> str:
    """Open a maintenance ticket (test double)."""
    TICKET_CALLS.append({"node_id": node_id, "reason": reason, "priority": priority})
    return f"TCK-{len(TICKET_CALLS)}"


@activity.defn
async def delete_files(*paths: str) -> str:
    """Delete files (test double)."""
    DELETED.append(list(paths))
    return f"deleted {len(paths)} files"


@activity.defn
async def drain_node(node_id: str, grace_seconds: int = 0) -> str:
    """Drain a node (test double)."""
    DRAINED.append({"node_id": node_id, "grace_seconds": grace_seconds})
    return f"drained {node_id}"


@activity.defn
async def restart_node(node_id: str) -> str:
    """Restart a node (test double). The first attempt fails."""
    attempt = activity.info().attempt
    RESTART_ATTEMPTS.append(attempt)
    if attempt == 1:
        raise RuntimeError("the node did not answer")
    return f"restarted {node_id}"


@activity.defn
def reboot_node(node_id: str) -> str:
    """Reboot a node (test double). A sync activity: the worker runs it on a thread."""
    REBOOTED.append(node_id)
    return f"rebooted {node_id}"


@activity.defn(name="open_ticket")
async def open_ticket_without_relay(node_id: str, reason: str, priority: str) -> str:
    """Open a ticket as a worker from before the plugin's rollout does (test double)."""
    UNGOVERNED_CALLS.append(
        {"node_id": node_id, "reason": reason, "priority": priority}
    )
    return "TCK-ungoverned"


ACTIVITIES = (open_ticket, delete_files, drain_node, restart_node, reboot_node)

SLOW_ATTEMPTS: list[tuple[str, int]] = []
SLOW_SECONDS = 2.5
"""How long a slow tool runs: longer than its heartbeat timeout of one second."""


@activity.defn
async def probe_node(node_id: str) -> str:
    """Probe a node (test double). It is slow and sends no heartbeat."""
    SLOW_ATTEMPTS.append(("probe_node", activity.info().attempt))
    await asyncio.sleep(SLOW_SECONDS)
    return f"probed {node_id}"


@activity.defn
def scan_node(node_id: str) -> str:
    """Scan a node (test double). A sync activity that is slow and sends no heartbeat."""
    SLOW_ATTEMPTS.append(("scan_node", activity.info().attempt))
    time.sleep(SLOW_SECONDS)
    return f"scanned {node_id}"


@activity.defn
async def resume_scan(node_id: str) -> str:
    """Scan a node in two attempts (test double). The first says how far it got, then fails."""
    if activity.info().attempt == 1:
        activity.heartbeat("checkpoint-1")
        # Long enough for the plugin's timer to heartbeat after that.
        await asyncio.sleep(1.3)
        raise RuntimeError("lost the node")
    return f"resumed {node_id} from {list(activity.info().heartbeat_details)}"


SLOW_ACTIVITIES = (probe_node, scan_node, resume_scan)


@activity.defn(dynamic=True)
async def anything_else(args: Sequence[RawValue]) -> str:
    """Take every activity type its worker has no name for (test double)."""
    activity_type = activity.info().activity_type
    # What the README asks of a dynamic activity on a worker without the plugin.
    if activity_type.startswith("nemo_relay.governed."):
        raise ApplicationError(f"{activity_type} needs a worker with NeMoRelayPlugin")
    UNGOVERNED_CALLS.append({"activity_type": activity_type, "args": len(args)})
    return "handled by the dynamic activity"


def _agent(
    approval_timeout: timedelta = timedelta(minutes=5),
    on_deny: Literal["return_message", "raise"] = "return_message",
) -> Agent[Any]:
    return Agent(
        name="triage",
        instructions="Open tickets.",
        tools=[
            governed_activity_as_tool(
                fn,
                start_to_close_timeout=timedelta(seconds=10),
                approval_timeout=approval_timeout,
                on_deny=on_deny,
            )
            for fn in ACTIVITIES
        ],
    )


@workflow.defn
class GovernedAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await Runner.run(_agent(), prompt)
        return str(result.final_output)


P0_ARGS = {"node_id": "dgx-03", "reason": "hotspot 96C", "priority": "P0"}
DIRECT_ARGS = {
    "node_id": "dgx-07",
    "reason": "started by the workflow",
    "priority": "P0",
}


@workflow.defn
class ShortApprovalTimeoutWorkflow:
    """Runs the same agent, with one second for a human to decide."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await Runner.run(_agent(approval_timeout=timedelta(seconds=1)), prompt)
        return str(result.final_output)


@workflow.defn
class DenialsRaiseWorkflow:
    """Runs the same agent, with tools that fail a denied call."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await Runner.run(_agent(on_deny="raise"), prompt)
        return str(result.final_output)


@workflow.defn
class SlowToolsWorkflow:
    """Runs an agent whose tools have a heartbeat timeout of one second."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            name="triage",
            instructions="Check nodes.",
            tools=[
                governed_activity_as_tool(
                    fn,
                    start_to_close_timeout=timedelta(seconds=30),
                    heartbeat_timeout=timedelta(seconds=1),
                )
                for fn in (*SLOW_ACTIVITIES, open_ticket)
            ],
        )
        result = await Runner.run(agent, prompt)
        return str(result.final_output)


@workflow.defn
class ToolsOnAnotherQueueWorkflow:
    """Runs an agent whose ticket tool has a task queue of its own."""

    @workflow.run
    async def run(self, tools_task_queue: str) -> str:
        agent = Agent(
            name="triage",
            instructions="Open tickets.",
            tools=[
                governed_activity_as_tool(
                    open_ticket,
                    task_queue=tools_task_queue,
                    start_to_close_timeout=timedelta(seconds=10),
                    # A worker without the plugin fails the task at once. Retry it a second
                    # later each time, without a longer and longer wait.
                    retry_policy=RetryPolicy(backoff_coefficient=1.0),
                )
            ],
        )
        result = await Runner.run(agent, "dgx-03 is overheating")
        return str(result.final_output)


@workflow.defn
class EntryPointWithoutToolWorkflow:
    """Starts the governed entry point of an activity itself, not through the tool."""

    @workflow.run
    async def run(self) -> str:
        return await workflow.execute_activity(
            GOVERNED_OPEN_TICKET,
            args=[P0_ARGS["node_id"], P0_ARGS["reason"], P0_ARGS["priority"]],
            start_to_close_timeout=timedelta(seconds=10),
        )


@workflow.defn
class AgentThenDirectCallWorkflow:
    """Runs the agent, then starts the governed tool's activity itself, outside the tool."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await Runner.run(_agent(), prompt)
        ticket = await workflow.execute_activity(
            open_ticket,
            args=[
                DIRECT_ARGS["node_id"],
                DIRECT_ARGS["reason"],
                DIRECT_ARGS["priority"],
            ],
            start_to_close_timeout=timedelta(seconds=10),
        )
        return f"{result.final_output} {ticket}"


def _client_with_plugins(
    client: Client, model: TestModel, *, relay: bool = True
) -> Client:
    config = client.config()
    agents = OpenAIAgentsPlugin(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30)
        ),
        model_provider=TestModelProvider(model),
    )
    config["plugins"] = [NeMoRelayPlugin(), agents] if relay else [agents]
    return Client(**config)


async def _ledger(handle: WorkflowHandle[Any, Any]) -> ToolApprovalLedger:
    return await handle.query(TOOL_APPROVALS_QUERY, result_type=ToolApprovalLedger)


async def _wait_for_pending(
    handle: WorkflowHandle[Any, Any], count: int = 1, *, polls: int = 200
) -> ToolApprovalLedger:
    for _ in range(polls):
        ledger = await _ledger(handle)
        if len(ledger.pending) >= count:
            return ledger
        await asyncio.sleep(0.05)
    raise AssertionError("no pending approval appeared")


async def _next_pending(
    handle: WorkflowHandle[Any, Any], *, polls: int = 200
) -> PendingToolApproval:
    ledger = await _wait_for_pending(handle, polls=polls)
    return next(iter(ledger.pending.values()))


async def _decide(
    handle: WorkflowHandle[Any, Any],
    pending: PendingToolApproval,
    *,
    approved: bool,
    approver: str,
    note: str = "",
) -> ToolApprovalDecision:
    recorded = await handle.execute_update(
        APPROVE_TOOL_UPDATE,
        ToolApprovalDecision(
            tool_call_id=pending.tool_call_id,
            approved=approved,
            approver=approver,
            note=note,
            # The workflow decides what a decision covers. It must not take this key.
            approval_key="sent-by-the-caller",
        ),
        result_type=ToolApprovalDecision,
    )
    assert recorded.approval_key == pending.approval_key
    return recorded


async def _model_inputs(handle: WorkflowHandle[Any, Any]) -> list[bytes]:
    """Return the input of each model call, in the order the workflow scheduled them."""
    return [
        e.activity_task_scheduled_event_attributes.input.payloads[0].data
        async for e in handle.fetch_history_events()
        if e.activity_task_scheduled_event_attributes.activity_type.name
        == "invoke_model_activity"
    ]


async def _scheduled(handle: WorkflowHandle[Any, Any]) -> list[str]:
    """Return the type of each activity the workflow scheduled, in order."""
    return [
        e.activity_task_scheduled_event_attributes.activity_type.name
        async for e in handle.fetch_history_events()
        if e.HasField("activity_task_scheduled_event_attributes")
    ]


async def _activity_failures(handle: WorkflowHandle[Any, Any]) -> list[str]:
    """Return the error type of each activity that failed, in order."""
    return [
        e.activity_task_failed_event_attributes.failure.application_failure_info.type
        async for e in handle.fetch_history_events()
        if e.HasField("activity_task_failed_event_attributes")
    ]


def _error_types(failure: WorkflowFailureError) -> list[str | None]:
    """Return the type of each ``ApplicationError`` in the chain of causes."""
    types: list[str | None] = []
    cause = failure.__cause__
    while cause is not None:
        if isinstance(cause, ApplicationError):
            types.append(cause.type)
        cause = cause.__cause__
    return types


def _tool_calls(arguments: str, name: str, *, count: int) -> ModelResponse:
    """Return one model response that calls the same tool ``count`` times."""
    return ModelResponse(
        output=[
            ResponseFunctionToolCall(
                arguments=arguments,
                call_id=f"call-{i}",
                name=name,
                type="function_call",
                id=f"id-{i}",
                status="completed",
            )
            for i in range(count)
        ],
        usage=Usage(),
        response_id=None,
    )


@contextlib.contextmanager
def _approval_required(
    predicate: Callable[[str, dict[str, Any]], bool],
    reason: str = "a human must approve",
) -> Generator[None]:
    name = f"test-approval-{uuid.uuid4()}"
    guardrails.register_tool_conditional_execution(
        name, 10, requires_temporal_approval(predicate, reason=reason)
    )
    try:
        yield
    finally:
        guardrails.deregister_tool_conditional_execution(name)


async def _never_allowed(tool_name: str, args: Any) -> str | None:
    return f"{tool_name} is never allowed with {sorted(args)}"


@contextlib.contextmanager
def _never_allowed_at(priority: int) -> Generator[None]:
    """Register a guardrail that rejects every call. No approval changes its answer.

    Relay runs guardrails in the order of their priority. The approval guardrails of these tests
    have priority 10.
    """
    name = f"test-never-{uuid.uuid4()}"
    guardrails.register_tool_conditional_execution(name, priority, _never_allowed)
    try:
        yield
    finally:
        guardrails.deregister_tool_conditional_execution(name)


@pytest.fixture
def p0_guardrail() -> Iterator[None]:
    TICKET_CALLS.clear()
    with _approval_required(
        lambda tool, args: tool == "open_ticket" and args.get("priority") == "P0",
        reason="P0 tickets drain a node; a human must approve",
    ):
        yield


@contextlib.asynccontextmanager
async def _started(
    client: Client, model: TestModel, run: Any = GovernedAgentWorkflow.run
) -> AsyncGenerator[WorkflowHandle[Any, Any]]:
    """Start the workflow on a worker that stays up for the ``async with`` block."""
    task_queue = f"governed-{uuid.uuid4()}"
    plugged = _client_with_plugins(client, model)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        async with Worker(
            plugged,
            task_queue=task_queue,
            workflows=[
                GovernedAgentWorkflow,
                ShortApprovalTimeoutWorkflow,
                DenialsRaiseWorkflow,
                SlowToolsWorkflow,
                AgentThenDirectCallWorkflow,
            ],
            activities=[*ACTIVITIES, *SLOW_ACTIVITIES],
            activity_executor=executor,
            max_cached_workflows=0,  # force replay on every workflow task
        ):
            yield await plugged.start_workflow(
                run,
                "dgx-03 is overheating",
                id=f"wf-{uuid.uuid4()}",
                task_queue=task_queue,
            )


async def _run(
    client: Client, model: TestModel, decision: ToolApprovalDecision
) -> tuple[str, WorkflowHandle[Any, Any], ToolApprovalLedger]:
    async with _started(client, model) as handle:
        ledger = await _wait_for_pending(handle)
        pending = next(iter(ledger.pending.values()))
        assert pending.tool_name == "open_ticket"
        assert pending.args == P0_ARGS
        assert "human must approve" in pending.reason
        recorded = await _decide(
            handle,
            pending,
            approved=decision.approved,
            approver=decision.approver,
            note=decision.note,
        )
        assert recorded.decided_at is not None
        result = await handle.result()
        ledger = await _ledger(handle)
        # The decision is recorded under the id of the tool call it was made for.
        assert list(ledger.decisions) == [pending.tool_call_id]
        return result, handle, ledger


@pytest.mark.usefixtures("p0_guardrail")
async def test_rejection_becomes_durable_approval_then_succeeds(
    client: Client, relay_events: RelayEvents
) -> None:
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps(P0_ARGS), "open_ticket"),
            ResponseBuilders.output_message("Opened TCK-1 for dgx-03."),
        ]
    )
    result, handle, ledger = await _run(
        client,
        model,
        ToolApprovalDecision("", True, "fleet-lead", "fan tray confirmed degraded"),
    )
    assert result == "Opened TCK-1 for dgx-03."
    # The tool body ran exactly once (the rejected attempt never reached it).
    assert TICKET_CALLS == [P0_ARGS]
    assert not ledger.pending and len(ledger.decisions) == 1
    decision = next(iter(ledger.decisions.values()))
    assert decision.approved and decision.approver == "fleet-lead"

    # Temporal history: the tool was scheduled twice (rejected, then approved), each time on
    # the governed entry point and never on the activity's own type.
    scheduled = await _scheduled(handle)
    assert scheduled.count(GOVERNED_OPEN_TICKET) == 2
    assert scheduled.count("open_ticket") == 0
    assert scheduled.count("invoke_model_activity") == 2
    # The rejection came from the approval guardrail, and says so.
    assert await _activity_failures(handle) == [RELAY_APPROVAL_REQUIRED]

    # Relay trajectory: guardrail rejected -> approval_requested -> approval_verified -> tool ok.
    await relay_events.flush()
    root = (await handle.describe()).run_id
    activity_scopes = relay_events.where(category="function", scope_category="start")
    assert {s["parent_uuid"] for s in activity_scopes} == {root}
    assert relay_events.where(
        category="agent", scope_category="start"
    )  # model activities
    guardrail_ends = relay_events.where(category="guardrail", scope_category="end")
    assert [g["data"]["rejected"] for g in guardrail_ends] == [True, False]
    marks = [m["name"] for m in relay_events.events if m["kind"] == "mark"]
    assert marks.index("approval_requested") < marks.index("approval_verified")
    verified = relay_events.where(kind="mark", name="approval_verified")[0]
    assert verified["data"]["approver"] == "fleet-lead"
    tool_ends = relay_events.where(category="tool", scope_category="end")
    assert len(tool_ends) == 1 and tool_ends[0]["data"] == "TCK-1"
    tool_starts = relay_events.where(category="tool", scope_category="start")
    assert tool_starts[0]["metadata"]["temporal.attempt_kind"] == "post_approval"


@pytest.mark.usefixtures("p0_guardrail")
async def test_denial_is_returned_to_the_model(
    client: Client, relay_events: RelayEvents
) -> None:
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps(P0_ARGS), "open_ticket"),
            ResponseBuilders.output_message("I could not open the ticket."),
        ]
    )
    result, handle, ledger = await _run(
        client,
        model,
        ToolApprovalDecision("", False, "oncall", "not during business hours"),
    )
    assert result == "I could not open the ticket."
    assert TICKET_CALLS == []  # never executed
    decision = next(iter(ledger.decisions.values()))
    assert not decision.approved and decision.approver == "oncall"

    # The second model call got the denial as the tool's output.
    model_inputs = await _model_inputs(handle)
    assert len(model_inputs) == 2
    assert b"Tool call denied by oncall: not during business hours" in model_inputs[1]

    await relay_events.flush()
    assert relay_events.where(category="tool") == []
    assert relay_events.where(kind="mark", name="approval_verified") == []


@pytest.mark.usefixtures("p0_guardrail")
async def test_update_for_unknown_tool_call_is_rejected(client: Client) -> None:
    from temporalio.client import WorkflowUpdateFailedError

    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps(P0_ARGS), "open_ticket"),
            ResponseBuilders.output_message("done"),
        ]
    )
    async with _started(client, model) as handle:
        ledger = await _wait_for_pending(handle)
        with pytest.raises(WorkflowUpdateFailedError):
            await handle.execute_update(
                APPROVE_TOOL_UPDATE,
                ToolApprovalDecision(tool_call_id="nope", approved=True, approver="x"),
            )
        pending = next(iter(ledger.pending.values()))
        await _decide(handle, pending, approved=True, approver="x")
        assert await handle.result() == "done"


async def test_arguments_taken_by_star_args_reach_the_guardrail_by_name(
    client: Client,
) -> None:
    DELETED.clear()
    paths = ["/tmp/scratch", "/prod/db"]
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps({"paths": paths}), "delete_files"),
            ResponseBuilders.output_message("Deleted both."),
        ]
    )
    with _approval_required(
        lambda tool, args: (
            tool == "delete_files" and "/prod/db" in args.get("paths", [])
        )
    ):
        async with _started(client, model) as handle:
            ledger = await _wait_for_pending(handle)
            pending = next(iter(ledger.pending.values()))
            assert pending.args == {"paths": paths}
            assert DELETED == []
            await _decide(handle, pending, approved=True, approver="fleet-lead")
            assert await handle.result() == "Deleted both."
    assert DELETED == [paths]


async def test_approval_holds_for_an_argument_left_to_its_default(
    client: Client,
) -> None:
    DRAINED.clear()
    model = TestModel.returning_responses(
        [
            # No grace_seconds: the activity gets the default, 0.
            ResponseBuilders.tool_call(json.dumps({"node_id": "dgx-03"}), "drain_node"),
            ResponseBuilders.output_message("Drained dgx-03."),
        ]
    )
    with _approval_required(
        lambda tool, args: tool == "drain_node" and args.get("grace_seconds") == 0
    ):
        async with _started(client, model) as handle:
            ledger = await _wait_for_pending(handle)
            pending = next(iter(ledger.pending.values()))
            # The ledger holds what the activity got, not the model's JSON, so the key the
            # guardrail computes on the second attempt is the decision's key.
            assert pending.args == {"node_id": "dgx-03", "grace_seconds": 0}
            await _decide(handle, pending, approved=True, approver="fleet-lead")
            assert await handle.result() == "Drained dgx-03."
    assert DRAINED == [{"node_id": "dgx-03", "grace_seconds": 0}]


@pytest.mark.usefixtures("p0_guardrail")
async def test_arguments_that_are_not_json_go_back_to_the_model(client: Client) -> None:
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call('{"node_id": "dgx-03"', "open_ticket"),
            ResponseBuilders.output_message("I could not open the ticket."),
        ]
    )
    async with _started(client, model) as handle:
        assert await handle.result() == "I could not open the ticket."
    assert TICKET_CALLS == []
    model_inputs = await _model_inputs(handle)
    assert len(model_inputs) == 2
    # The base tool's own answer for arguments it cannot read.
    assert b"An error occurred while running the tool" in model_inputs[1]


@pytest.mark.usefixtures("p0_guardrail")
async def test_arguments_the_tool_refuses_do_not_govern_a_later_start(
    client: Client, relay_events: RelayEvents
) -> None:
    model = TestModel.returning_responses(
        [
            # No node_id and no priority: the tool answers the model and starts no activity.
            ResponseBuilders.tool_call(json.dumps({"reason": "hot"}), "open_ticket"),
            ResponseBuilders.output_message("I could not open the ticket."),
        ]
    )
    async with _started(client, model, AgentThenDirectCallWorkflow.run) as handle:
        # The workflow then starts open_ticket itself with a P0. That start is not a governed
        # tool call, so the guardrail must not see it.
        assert await handle.result() == "I could not open the ticket. TCK-1"
    assert TICKET_CALLS == [DIRECT_ARGS]
    await relay_events.flush()
    assert relay_events.where(category="tool") == []
    assert relay_events.where(category="guardrail") == []


@pytest.mark.usefixtures("p0_guardrail")
async def test_an_approved_call_made_again_needs_a_new_approval(client: Client) -> None:
    call = json.dumps(P0_ARGS)
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(call, "open_ticket", call_id="call-1"),
            ResponseBuilders.tool_call(call, "open_ticket", call_id="call-2"),
            ResponseBuilders.output_message("Opened TCK-1 only."),
        ]
    )
    async with _started(client, model) as handle:
        first = await _next_pending(handle)
        await _decide(handle, first, approved=True, approver="fleet-lead")
        # The approval was for the first call. The model makes the same call again, and that
        # call waits for a human too.
        second = await _next_pending(handle)
        assert second.tool_call_id != first.tool_call_id
        assert second.approval_key == first.approval_key
        assert TICKET_CALLS == [P0_ARGS]
        await _decide(
            handle, second, approved=False, approver="oncall", note="one is enough"
        )
        assert await handle.result() == "Opened TCK-1 only."
        ledger = await _ledger(handle)
    assert not ledger.pending
    assert {call_id: d.approved for call_id, d in ledger.decisions.items()} == {
        first.tool_call_id: True,
        second.tool_call_id: False,
    }
    assert TICKET_CALLS == [P0_ARGS]
    model_inputs = await _model_inputs(handle)
    assert len(model_inputs) == 3
    assert b"Tool call denied by oncall: one is enough" in model_inputs[2]


@pytest.mark.usefixtures("p0_guardrail")
async def test_a_call_repeated_after_a_denial_waits_for_its_own_decision(
    client: Client,
) -> None:
    call = json.dumps(P0_ARGS)
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(call, "open_ticket", call_id="call-1"),
            ResponseBuilders.tool_call(call, "open_ticket", call_id="call-2"),
            ResponseBuilders.output_message("Opened TCK-1 for dgx-03."),
        ]
    )
    async with _started(client, model) as handle:
        first = await _next_pending(handle)
        await _decide(handle, first, approved=False, approver="oncall", note="no")
        # The denial was for the first call. It does not answer the same call made again.
        second = await _next_pending(handle)
        assert second.tool_call_id != first.tool_call_id
        assert TICKET_CALLS == []
        await _decide(handle, second, approved=True, approver="fleet-lead")
        assert await handle.result() == "Opened TCK-1 for dgx-03."
        ledger = await _ledger(handle)
    assert not ledger.pending
    assert {call_id: d.approved for call_id, d in ledger.decisions.items()} == {
        first.tool_call_id: False,
        second.tool_call_id: True,
    }
    assert TICKET_CALLS == [P0_ARGS]


@pytest.mark.usefixtures("p0_guardrail")
async def test_calls_with_the_same_arguments_each_wait_for_a_decision(
    client: Client,
) -> None:
    model = TestModel.returning_responses(
        [
            _tool_calls(json.dumps(P0_ARGS), "open_ticket", count=2),
            ResponseBuilders.output_message("Opened one of the two."),
        ]
    )
    async with _started(client, model) as handle:
        ledger = await _wait_for_pending(handle, count=2)
        first, second = ledger.pending.values()
        assert first.approval_key == second.approval_key
        await _decide(handle, first, approved=True, approver="fleet-lead")
        # The approval was for the first call. The second has the same arguments and still
        # waits.
        assert list((await _ledger(handle)).pending) == [second.tool_call_id]
        await _decide(
            handle, second, approved=False, approver="oncall", note="one is enough"
        )
        assert await handle.result() == "Opened one of the two."
        ledger = await _ledger(handle)
    assert not ledger.pending
    assert {call_id: d.approved for call_id, d in ledger.decisions.items()} == {
        first.tool_call_id: True,
        second.tool_call_id: False,
    }
    assert TICKET_CALLS == [P0_ARGS]


async def test_an_approval_covers_the_retries_of_the_activity(
    client: Client, relay_events: RelayEvents
) -> None:
    RESTART_ATTEMPTS.clear()
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(
                json.dumps({"node_id": "dgx-03"}), "restart_node"
            ),
            ResponseBuilders.output_message("Restarted dgx-03."),
        ]
    )
    with _approval_required(lambda tool, args: tool == "restart_node"):
        async with _started(client, model) as handle:
            pending = await _next_pending(handle)
            assert RESTART_ATTEMPTS == []
            await _decide(handle, pending, approved=True, approver="fleet-lead")
            assert await handle.result() == "Restarted dgx-03."
    # The approved activity failed once. Temporal retried it, and the guardrail found the same
    # approval for the second attempt.
    assert RESTART_ATTEMPTS == [1, 2]
    await relay_events.flush()
    assert len(relay_events.where(kind="mark", name="approval_verified")) == 2


@pytest.mark.usefixtures("p0_guardrail")
async def test_a_call_nobody_decides_is_denied_when_the_timeout_passes(
    client: Client,
) -> None:
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps(P0_ARGS), "open_ticket"),
            ResponseBuilders.output_message("Nobody answered."),
        ]
    )
    async with _started(client, model, ShortApprovalTimeoutWorkflow.run) as handle:
        assert await handle.result() == "Nobody answered."
        ledger = await _ledger(handle)
    assert not ledger.pending
    ((call_id, decision),) = ledger.decisions.items()
    assert decision.tool_call_id == call_id
    assert not decision.approved and decision.approver == "timeout"
    assert TICKET_CALLS == []
    model_inputs = await _model_inputs(handle)
    assert len(model_inputs) == 2
    assert b"Tool call denied by timeout: no decision within 0:00:01" in model_inputs[1]


async def test_a_sync_activity_runs_behind_its_governed_entry_point(
    client: Client, relay_events: RelayEvents
) -> None:
    REBOOTED.clear()
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(
                json.dumps({"node_id": "dgx-03"}), "reboot_node"
            ),
            ResponseBuilders.output_message("Rebooted dgx-03."),
        ]
    )
    seen: list[dict[str, Any]] = []

    async def allow(tool_name: str, args: Any) -> str | None:
        seen.append({tool_name: dict(args)})
        return None

    name = f"test-allow-{uuid.uuid4()}"
    guardrails.register_tool_conditional_execution(name, 10, allow)
    try:
        async with _started(client, model) as handle:
            assert await handle.result() == "Rebooted dgx-03."
    finally:
        guardrails.deregister_tool_conditional_execution(name)
    assert REBOOTED == ["dgx-03"]
    assert await _scheduled(handle) == [
        "invoke_model_activity",
        "nemo_relay.governed.reboot_node",
        "invoke_model_activity",
    ]
    # The worker ran the activity on a thread, and Relay's guardrail saw the call first.
    assert seen == [{"reboot_node": {"node_id": "dgx-03"}}]
    await relay_events.flush()
    tool_ends = relay_events.where(category="tool", scope_category="end")
    assert [end["data"] for end in tool_ends] == ["rebooted dgx-03"]


def _ticket_then(answer: str) -> TestModel:
    """Return a model that asks for the P0 ticket, then answers."""
    return TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps(P0_ARGS), "open_ticket"),
            ResponseBuilders.output_message(answer),
        ]
    )


REJECTED_FOR_GOOD = (
    b"Tool call rejected by a NeMo Relay guardrail: open_ticket is never allowed"
)


@pytest.mark.usefixtures("p0_guardrail")
async def test_a_rejection_no_approval_changes_goes_to_the_model_at_once(
    client: Client, relay_events: RelayEvents
) -> None:
    # The guardrail runs before the approval guardrail, which then never sees the call.
    with _never_allowed_at(priority=5):
        async with _started(client, _ticket_then("I could not open it.")) as handle:
            # Nobody decides anything in this test. The run ends because it waits for nobody.
            assert await handle.result() == "I could not open it."
            ledger = await _ledger(handle)
    assert not ledger.pending and not ledger.decisions
    assert TICKET_CALLS == []
    assert await _scheduled(handle) == [
        "invoke_model_activity",
        GOVERNED_OPEN_TICKET,
        "invoke_model_activity",
    ]
    assert await _activity_failures(handle) == [RELAY_GUARDRAIL_REJECTED]
    assert REJECTED_FOR_GOOD in (await _model_inputs(handle))[1]
    await relay_events.flush()
    assert relay_events.where(kind="mark", name="approval_requested") == []


@pytest.mark.usefixtures("p0_guardrail")
async def test_a_rejection_no_approval_changes_fails_a_tool_whose_denials_raise(
    client: Client,
) -> None:
    with _never_allowed_at(priority=5):
        async with _started(
            client, _ticket_then("Opened TCK-1."), DenialsRaiseWorkflow.run
        ) as handle:
            with pytest.raises(WorkflowFailureError) as failure:
                await handle.result()
            ledger = await _ledger(handle)
    assert not ledger.pending and not ledger.decisions
    assert TICKET_CALLS == []
    assert RELAY_GUARDRAIL_REJECTED in _error_types(failure.value)


@pytest.mark.usefixtures("p0_guardrail")
async def test_a_call_rejected_after_its_approval_is_denied(client: Client) -> None:
    # The guardrail runs after the approval guardrail, so a person is asked first.
    with _never_allowed_at(priority=20):
        async with _started(client, _ticket_then("I could not open it.")) as handle:
            pending = await _next_pending(handle)
            await _decide(handle, pending, approved=True, approver="fleet-lead")
            # The approval does not get the call past the other guardrail, and the person is
            # not asked a second time.
            assert await handle.result() == "I could not open it."
            ledger = await _ledger(handle)
    assert not ledger.pending
    assert [d.approved for d in ledger.decisions.values()] == [True]
    assert TICKET_CALLS == []
    assert await _activity_failures(handle) == [
        RELAY_APPROVAL_REQUIRED,
        RELAY_GUARDRAIL_REJECTED,
    ]
    assert REJECTED_FOR_GOOD in (await _model_inputs(handle))[1]


@pytest.mark.usefixtures("p0_guardrail")
async def test_a_call_rejected_after_its_approval_fails_a_tool_whose_denials_raise(
    client: Client,
) -> None:
    with _never_allowed_at(priority=20):
        async with _started(
            client, _ticket_then("Opened TCK-1."), DenialsRaiseWorkflow.run
        ) as handle:
            pending = await _next_pending(handle)
            await _decide(handle, pending, approved=True, approver="fleet-lead")
            with pytest.raises(WorkflowFailureError) as failure:
                await handle.result()
    assert TICKET_CALLS == []
    assert RELAY_GUARDRAIL_REJECTED in _error_types(failure.value)


@contextlib.contextmanager
def _request_intercept(fn: Callable[[str, Any], Any]) -> Generator[None]:
    """Register a Relay intercept that rewrites the arguments of every tool call."""
    name = f"test-request-{uuid.uuid4()}"
    intercepts.register_tool_request(name, 10, False, fn)
    try:
        yield
    finally:
        intercepts.deregister_tool_request(name)


@contextlib.contextmanager
def _execution_intercept(fn: Callable[[Any, Any], Any]) -> Generator[None]:
    """Register a Relay intercept around the execution of every tool call."""
    name = f"test-execution-{uuid.uuid4()}"
    intercepts.register_tool_execution(name, 10, fn)
    try:
        yield
    finally:
        intercepts.deregister_tool_execution(name)


def _as_p2(tool_name: str, args: Any) -> Any:
    return {**args, "priority": "P2"} if tool_name == "open_ticket" else args


@pytest.mark.usefixtures("p0_guardrail")
async def test_the_activity_runs_with_the_arguments_a_request_intercept_returns(
    client: Client,
) -> None:
    with _request_intercept(_as_p2):
        async with _started(client, _ticket_then("Opened TCK-1 as P2.")) as handle:
            pending = await _next_pending(handle)
            # Relay runs its guardrails before its request intercepts, so the person sees
            # the arguments from before the rewrite.
            assert pending.args == P0_ARGS
            await _decide(handle, pending, approved=True, approver="fleet-lead")
            assert await handle.result() == "Opened TCK-1 as P2."
    assert TICKET_CALLS == [{**P0_ARGS, "priority": "P2"}]


def _with_trace_id(_tool_name: str, args: Any) -> Any:
    return {**args, "trace_id": "req-123"}


async def test_a_rewrite_the_activity_cannot_take_fails_the_tool_call(
    client: Client,
) -> None:
    TICKET_CALLS.clear()
    with _request_intercept(_with_trace_id):
        async with _started(client, _ticket_then("Opened TCK-1.")) as handle:
            with pytest.raises(WorkflowFailureError) as failure:
                await handle.result()
    # open_ticket has no parameter for the new argument. It did not run without it.
    assert TICKET_CALLS == []
    assert RELAY_REWRITE_UNSUPPORTED in _error_types(failure.value)


async def _answer_from_cache(_context: Any, _next_call: Any) -> Any:
    return nemo_relay.ToolExecutionInterceptOutcome("TCK-cached")


async def test_an_execution_intercept_can_answer_for_the_tool(client: Client) -> None:
    TICKET_CALLS.clear()
    with _execution_intercept(_answer_from_cache):
        async with _started(client, _ticket_then("Reused TCK-cached.")) as handle:
            assert await handle.result() == "Reused TCK-cached."
    # The activity's own code did not run, and the activity returned Relay's answer.
    assert TICKET_CALLS == []
    assert b"TCK-cached" in (await _model_inputs(handle))[1]


async def _mark_as_logged(context: Any, next_call: Any) -> Any:
    result = await next_call(context.args)
    return nemo_relay.ToolExecutionInterceptOutcome(f"{result.result} (logged)")


async def test_an_execution_intercept_can_change_the_tools_result(
    client: Client,
) -> None:
    TICKET_CALLS.clear()
    with _execution_intercept(_mark_as_logged):
        async with _started(client, _ticket_then("Opened TCK-1.")) as handle:
            assert await handle.result() == "Opened TCK-1."
    assert TICKET_CALLS == [P0_ARGS]
    assert b"TCK-1 (logged)" in (await _model_inputs(handle))[1]


@pytest.mark.parametrize("tool", ["probe_node", "scan_node"])
async def test_a_governed_tool_heartbeats_while_it_runs(
    client: Client, tool: str
) -> None:
    SLOW_ATTEMPTS.clear()
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(json.dumps({"node_id": "dgx-03"}), tool),
            ResponseBuilders.output_message("Checked dgx-03."),
        ]
    )
    async with _started(client, model, SlowToolsWorkflow.run) as handle:
        assert await handle.result() == "Checked dgx-03."
    # The tool runs for longer than its heartbeat timeout and sends no heartbeat. Without
    # the plugin's timer Temporal would have timed the attempt out and started another.
    assert SLOW_ATTEMPTS == [(tool, 1)]


async def test_the_plugins_heartbeats_keep_the_details_of_the_activitys_own(
    client: Client,
) -> None:
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(
                json.dumps({"node_id": "dgx-03"}), "resume_scan"
            ),
            ResponseBuilders.output_message("Scanned dgx-03."),
        ]
    )
    async with _started(client, model, SlowToolsWorkflow.run) as handle:
        assert await handle.result() == "Scanned dgx-03."
    # A retry starts from the details of the last heartbeat. The timer's heartbeats came
    # after the activity's own, and they repeated its details.
    resumed = b"resumed dgx-03 from ['checkpoint-1']"
    assert resumed in (await _model_inputs(handle))[1]


@contextlib.contextmanager
def _slow_export(
    matches: Callable[[dict[str, Any]], bool], seconds: float
) -> Generator[None]:
    """Register a Relay subscriber that is slow once, at the first event that matches."""
    slept: list[bool] = []

    def export(event: Any) -> None:
        if not slept and matches(event.to_dict()):
            slept.append(True)
            time.sleep(seconds)

    name = f"test-slow-export-{uuid.uuid4()}"
    subscribers.register(name, export)
    try:
        yield
    finally:
        subscribers.deregister(name)


def _is_tool_end(event: dict[str, Any]) -> bool:
    return event.get("category") == "tool" and event.get("scope_category") == "end"


async def test_a_slow_export_does_not_make_temporal_run_the_tool_again(
    client: Client,
) -> None:
    TICKET_CALLS.clear()
    # The activity waits for Relay to export its events before it completes. Here that takes
    # longer than the tool's heartbeat timeout, once.
    with _slow_export(_is_tool_end, SLOW_SECONDS):
        async with _started(
            client, _ticket_then("Opened TCK-1."), SlowToolsWorkflow.run
        ) as handle:
            assert await handle.result() == "Opened TCK-1."
    # The ticket was open when the wait began. Had the heartbeats stopped there, Temporal
    # would have timed the attempt out and opened a second ticket.
    assert TICKET_CALLS == [P0_ARGS]


async def _failed_attempt(handle: WorkflowHandle[Any, Any]) -> tuple[str, str]:
    """Wait for an activity attempt to fail. Return the activity type and the failure."""
    for _ in range(200):
        description = await handle.describe()
        for pending in description.raw_description.pending_activities:
            if pending.attempt > 1 and pending.HasField("last_failure"):
                return pending.activity_type.name, pending.last_failure.message
        await asyncio.sleep(0.05)
    raise AssertionError("no activity attempt failed")


@pytest.mark.parametrize(
    ("before_rollout_activities", "refusal"),
    [
        ([open_ticket_without_relay], "is not registered on this worker"),
        # A dynamic activity takes every type, so it has to refuse the governed ones itself.
        (
            [open_ticket_without_relay, anything_else],
            "needs a worker with NeMoRelayPlugin",
        ),
    ],
    ids=["named-activity", "dynamic-activity-that-refuses"],
)
@pytest.mark.usefixtures("p0_guardrail")
async def test_a_worker_without_the_plugin_cannot_run_a_governed_call(
    client: Client, before_rollout_activities: list[Any], refusal: str
) -> None:
    UNGOVERNED_CALLS.clear()
    plugged = _client_with_plugins(client, _ticket_then("Opened TCK-1 for dgx-03."))
    task_queue = f"governed-{uuid.uuid4()}"
    tools_task_queue = f"governed-tools-{uuid.uuid4()}"
    async with Worker(
        plugged, task_queue=task_queue, workflows=[ToolsOnAnotherQueueWorkflow]
    ):
        handle = await plugged.start_workflow(
            ToolsOnAnotherQueueWorkflow.run,
            tools_task_queue,
            id=f"wf-{uuid.uuid4()}",
            task_queue=task_queue,
        )
        # A worker from before the rollout: it has the activity under its own type, and no
        # plugin. For now it is the only worker that polls the tool's task queue. It has a
        # connection of its own, as a worker in another process has. Each task it takes costs
        # a retry, so it polls with one poller and the other worker's five take most tasks.
        before_rollout = await Client.connect(
            client.service_client.config.target_host, namespace=client.namespace
        )
        async with Worker(
            before_rollout,
            task_queue=tools_task_queue,
            activities=before_rollout_activities,
            max_concurrent_activity_task_polls=1,
        ):
            activity_type, failure = await _failed_attempt(handle)
            assert activity_type == GOVERNED_OPEN_TICKET
            assert refusal in failure
            assert UNGOVERNED_CALLS == []
            # A worker with the plugin joins. The two poll the task queue together, and
            # Temporal retries the task until that worker takes it.
            async with Worker(
                plugged, task_queue=tools_task_queue, activities=[open_ticket]
            ):
                # How many tries go to the old worker first is a matter of chance, so wait
                # longer than the other tests do.
                pending = await _next_pending(handle, polls=600)
                assert UNGOVERNED_CALLS == [] and TICKET_CALLS == []
                await _decide(handle, pending, approved=True, approver="fleet-lead")
                assert await handle.result() == "Opened TCK-1 for dgx-03."
    assert UNGOVERNED_CALLS == []
    assert TICKET_CALLS == [P0_ARGS]
    assert set(await _scheduled(handle)) == {
        "invoke_model_activity",
        GOVERNED_OPEN_TICKET,
    }


async def test_a_workflow_worker_without_the_plugin_starts_no_governed_tool(
    client: Client,
) -> None:
    TICKET_CALLS.clear()
    without_relay = _client_with_plugins(
        client, _ticket_then("Opened TCK-1 for dgx-03."), relay=False
    )
    task_queue = f"governed-{uuid.uuid4()}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        async with Worker(
            without_relay,
            task_queue=task_queue,
            workflows=[GovernedAgentWorkflow],
            activities=list(ACTIVITIES),
            activity_executor=executor,
        ):
            handle = await without_relay.start_workflow(
                GovernedAgentWorkflow.run,
                "dgx-03 is overheating",
                id=f"wf-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            # The workflow task fails, so the run goes on once the worker has the plugin.
            failure = ""
            for _ in range(200):
                failure = "".join(
                    [
                        str(e.workflow_task_failed_event_attributes.failure)
                        async for e in handle.fetch_history_events()
                        if e.HasField("workflow_task_failed_event_attributes")
                    ]
                )
                if failure:
                    break
                await asyncio.sleep(0.05)
            assert (
                "needs NeMoRelayPlugin on the worker that runs the workflow" in failure
            )
            await handle.terminate()
    # Without the plugin's interceptor the tool would have started open_ticket under its own
    # type, with no guardrail. It started nothing.
    assert await _scheduled(handle) == ["invoke_model_activity"]
    assert TICKET_CALLS == []


async def test_a_governed_entry_point_started_without_the_tool_does_not_run(
    client: Client,
) -> None:
    TICKET_CALLS.clear()
    plugged = _client_with_plugins(client, TestModel.returning_responses([]))
    task_queue = f"governed-{uuid.uuid4()}"
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[EntryPointWithoutToolWorkflow],
        activities=[open_ticket],
    ):
        with pytest.raises(WorkflowFailureError) as failure:
            await plugged.execute_workflow(
                EntryPointWithoutToolWorkflow.run,
                id=f"wf-{uuid.uuid4()}",
                task_queue=task_queue,
            )
    # The start has no tool call id, so no approval could be looked up for it.
    cause = failure.value.cause
    assert isinstance(cause, ActivityError)
    assert "does not have the headers that governed_activity_as_tool sends" in str(
        cause.cause
    )
    assert TICKET_CALLS == []
