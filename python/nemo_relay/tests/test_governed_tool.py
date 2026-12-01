"""End to end: Relay rejects a governed tool call, Temporal parks the run, a human approves,
the Relay guardrail consults the ledger and lets the re-execution through."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from datetime import timedelta
from typing import Any

import pytest
from agents import Agent, ModelResponse, Runner, Usage
from nemo_relay import guardrails
from openai.types.responses import ResponseFunctionToolCall

from temporalio import activity, workflow
from temporalio.client import Client, WorkflowHandle
from temporalio.nemo_relay import (
    APPROVE_TOOL_UPDATE,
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


def _agent() -> Agent[Any]:
    return Agent(
        name="triage",
        instructions="Open tickets.",
        tools=[
            governed_activity_as_tool(
                fn,
                start_to_close_timeout=timedelta(seconds=10),
                approval_timeout=timedelta(minutes=5),
            )
            for fn in (open_ticket, delete_files, drain_node)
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


def _client_with_plugins(client: Client, model: TestModel) -> Client:
    config = client.config()
    config["plugins"] = [
        NeMoRelayPlugin(),
        OpenAIAgentsPlugin(
            model_params=ModelActivityParameters(
                start_to_close_timeout=timedelta(seconds=30)
            ),
            model_provider=TestModelProvider(model),
        ),
    ]
    return Client(**config)


async def _ledger(handle: WorkflowHandle[Any, Any]) -> ToolApprovalLedger:
    return await handle.query(TOOL_APPROVALS_QUERY, result_type=ToolApprovalLedger)


async def _wait_for_pending(
    handle: WorkflowHandle[Any, Any], count: int = 1
) -> ToolApprovalLedger:
    for _ in range(200):
        ledger = await _ledger(handle)
        if len(ledger.pending) >= count:
            return ledger
        await asyncio.sleep(0.05)
    raise AssertionError("no pending approval appeared")


async def _decide(
    handle: WorkflowHandle[Any, Any],
    pending: PendingToolApproval,
    *,
    approved: bool,
    approver: str,
    note: str = "",
) -> ToolApprovalDecision:
    return await handle.execute_update(
        APPROVE_TOOL_UPDATE,
        ToolApprovalDecision(
            tool_call_id=pending.tool_call_id,
            approved=approved,
            approver=approver,
            note=note,
        ),
        result_type=ToolApprovalDecision,
    )


async def _model_inputs(handle: WorkflowHandle[Any, Any]) -> list[bytes]:
    """Return the input of each model call, in the order the workflow scheduled them."""
    return [
        e.activity_task_scheduled_event_attributes.input.payloads[0].data
        async for e in handle.fetch_history_events()
        if e.activity_task_scheduled_event_attributes.activity_type.name
        == "invoke_model_activity"
    ]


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
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[GovernedAgentWorkflow, AgentThenDirectCallWorkflow],
        activities=[open_ticket, delete_files, drain_node],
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
        return result, handle, await _ledger(handle)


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

    # Temporal history: the tool activity was scheduled twice (rejected, then approved).
    scheduled = [
        e.activity_task_scheduled_event_attributes.activity_type.name
        async for e in handle.fetch_history_events()
        if e.HasField("activity_task_scheduled_event_attributes")
    ]
    assert scheduled.count("open_ticket") == 2
    assert scheduled.count("invoke_model_activity") == 2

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
            # The ledger holds what the activity got, not the model's JSON, so the guardrail
            # finds the approval under the same key on the second attempt.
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
async def test_a_call_repeated_after_a_denial_leaves_nothing_pending(
    client: Client,
) -> None:
    call = json.dumps(P0_ARGS)
    model = TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(call, "open_ticket", call_id="call-1"),
            ResponseBuilders.tool_call(call, "open_ticket", call_id="call-2"),
            ResponseBuilders.output_message("I could not open the ticket."),
        ]
    )
    async with _started(client, model) as handle:
        ledger = await _wait_for_pending(handle)
        pending = next(iter(ledger.pending.values()))
        await _decide(handle, pending, approved=False, approver="oncall", note="no")
        assert await handle.result() == "I could not open the ticket."
        ledger = await _ledger(handle)
    # The denial stands for the same arguments, so the second call is denied without a wait. It
    # leaves no entry that a later update could decide.
    assert not ledger.pending
    assert [d.approver for d in ledger.decisions.values()] == ["oncall"]
    assert TICKET_CALLS == []
    model_inputs = await _model_inputs(handle)
    assert len(model_inputs) == 3
    assert model_inputs[2].count(b"Tool call denied by oncall: no") == 2


@pytest.mark.usefixtures("p0_guardrail")
async def test_one_decision_ends_every_wait_for_the_same_arguments(
    client: Client,
) -> None:
    model = TestModel.returning_responses(
        [
            _tool_calls(json.dumps(P0_ARGS), "open_ticket", count=2),
            ResponseBuilders.output_message("Opened both."),
        ]
    )
    async with _started(client, model) as handle:
        ledger = await _wait_for_pending(handle, count=2)
        first, second = ledger.pending.values()
        assert first.approval_key == second.approval_key
        await _decide(handle, first, approved=True, approver="fleet-lead")
        assert await handle.result() == "Opened both."
        ledger = await _ledger(handle)
    assert not ledger.pending and len(ledger.decisions) == 1
    assert TICKET_CALLS == [P0_ARGS, P0_ARGS]
