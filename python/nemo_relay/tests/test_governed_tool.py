"""End to end: Relay rejects a governed tool call, Temporal parks the run, a human approves,
the Relay guardrail consults the ledger and lets the re-execution through."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import timedelta
from typing import Any

import pytest
from agents import Agent, Runner
from nemo_relay import guardrails

from temporalio import activity, workflow
from temporalio.client import Client, WorkflowHandle
from temporalio.nemo_relay import (
    APPROVE_TOOL_UPDATE,
    TOOL_APPROVALS_QUERY,
    NeMoRelayPlugin,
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


@activity.defn
async def open_ticket(node_id: str, reason: str, priority: str) -> str:
    """Open a maintenance ticket (test double)."""
    TICKET_CALLS.append({"node_id": node_id, "reason": reason, "priority": priority})
    return f"TCK-{len(TICKET_CALLS)}"


@workflow.defn
class GovernedAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            name="triage",
            instructions="Open tickets.",
            tools=[
                governed_activity_as_tool(
                    open_ticket,
                    start_to_close_timeout=timedelta(seconds=10),
                    approval_timeout=timedelta(minutes=5),
                )
            ],
        )
        result = await Runner.run(agent, prompt)
        return str(result.final_output)


P0_ARGS = {"node_id": "dgx-03", "reason": "hotspot 96C", "priority": "P0"}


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


async def _wait_for_pending(handle: WorkflowHandle[Any, Any]) -> ToolApprovalLedger:
    for _ in range(200):
        ledger = await handle.query(
            TOOL_APPROVALS_QUERY, result_type=ToolApprovalLedger
        )
        if ledger.pending:
            return ledger
        await asyncio.sleep(0.05)
    raise AssertionError("no pending approval appeared")


@pytest.fixture
def p0_guardrail():
    name = f"test-p0-{uuid.uuid4()}"
    guardrails.register_tool_conditional_execution(
        name,
        10,
        requires_temporal_approval(
            lambda tool, args: tool == "open_ticket" and args.get("priority") == "P0",
            reason="P0 tickets drain a node; a human must approve",
        ),
    )
    TICKET_CALLS.clear()
    try:
        yield name
    finally:
        guardrails.deregister_tool_conditional_execution(name)


async def _run(
    client: Client, model: TestModel, decision: ToolApprovalDecision | None
) -> tuple[str, WorkflowHandle[Any, Any], ToolApprovalLedger]:
    task_queue = f"governed-{uuid.uuid4()}"
    plugged = _client_with_plugins(client, model)
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[GovernedAgentWorkflow],
        activities=[open_ticket],
        max_cached_workflows=0,  # force replay on every workflow task
    ):
        handle = await plugged.start_workflow(
            GovernedAgentWorkflow.run,
            "dgx-03 is overheating",
            id=f"wf-{uuid.uuid4()}",
            task_queue=task_queue,
        )
        ledger = await _wait_for_pending(handle)
        pending = next(iter(ledger.pending.values()))
        assert pending.tool_name == "open_ticket"
        assert pending.args == P0_ARGS
        assert "human must approve" in pending.reason
        if decision is not None:
            recorded = await handle.execute_update(
                APPROVE_TOOL_UPDATE,
                ToolApprovalDecision(
                    tool_call_id=pending.tool_call_id,
                    approved=decision.approved,
                    approver=decision.approver,
                    note=decision.note,
                ),
                result_type=ToolApprovalDecision,
            )
            assert recorded.decided_at is not None
        result = await handle.result()
        final = await handle.query(TOOL_APPROVALS_QUERY, result_type=ToolApprovalLedger)
        return result, handle, final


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
    model_inputs = [
        e.activity_task_scheduled_event_attributes.input.payloads[0].data
        async for e in handle.fetch_history_events()
        if e.activity_task_scheduled_event_attributes.activity_type.name
        == "invoke_model_activity"
    ]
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
    task_queue = f"governed-{uuid.uuid4()}"
    plugged = _client_with_plugins(client, model)
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[GovernedAgentWorkflow],
        activities=[open_ticket],
    ):
        handle = await plugged.start_workflow(
            GovernedAgentWorkflow.run,
            "x",
            id=f"wf-{uuid.uuid4()}",
            task_queue=task_queue,
        )
        ledger = await _wait_for_pending(handle)
        with pytest.raises(WorkflowUpdateFailedError):
            await handle.execute_update(
                APPROVE_TOOL_UPDATE,
                ToolApprovalDecision(tool_call_id="nope", approved=True, approver="x"),
            )
        pending = next(iter(ledger.pending.values()))
        await handle.execute_update(
            APPROVE_TOOL_UPDATE,
            ToolApprovalDecision(
                tool_call_id=pending.tool_call_id, approved=True, approver="x"
            ),
        )
        assert await handle.result() == "done"
