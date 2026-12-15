"""Unit tests for the approval key and the Temporal-querying guardrail."""

from __future__ import annotations

from typing import Any, cast

import pytest

from temporalio.client import Client
from temporalio.nemo_relay import (
    TOOL_APPROVALS_QUERY,
    ToolApprovalDecision,
    ToolApprovalLedger,
    approval_key,
    requires_temporal_approval,
)
from temporalio.nemo_relay._policy import governed_call
from temporalio.testing import ActivityEnvironment

ARGS = {"node_id": "dgx-03", "priority": "P0"}
REASON = "a human must approve"


def test_approval_key_is_stable_and_order_insensitive() -> None:
    a = approval_key(
        "open_ticket", {"node_id": "dgx-03", "priority": "P0", "reason": "hot"}
    )
    b = approval_key(
        "open_ticket", {"reason": "hot", "priority": "P0", "node_id": "dgx-03"}
    )
    assert a == b
    assert len(a) == 32
    assert approval_key("open_ticket", {"node_id": "dgx-03", "priority": "P1"}) != a
    assert (
        approval_key(
            "other_tool", {"node_id": "dgx-03", "priority": "P0", "reason": "hot"}
        )
        != a
    )


async def test_predicate_false_allows_without_temporal() -> None:
    guard = requires_temporal_approval(lambda name, args: args.get("priority") == "P0")
    assert await guard("open_ticket", {"priority": "P1"}) is None


async def test_predicate_true_outside_activity_fails_closed() -> None:
    guard = requires_temporal_approval(lambda name, args: True)
    with pytest.raises(RuntimeError, match="inside a Temporal activity"):
        await guard("open_ticket", {"priority": "P0"})


async def test_call_that_is_not_a_governed_tool_fails_closed() -> None:
    guard = requires_temporal_approval(lambda name, args: True)
    with pytest.raises(RuntimeError, match="governed_activity_as_tool"):
        await ActivityEnvironment().run(guard, "open_ticket", ARGS)


async def test_an_activity_without_a_client_fails_before_a_person_is_asked() -> None:
    guard = requires_temporal_approval(lambda name, args: True)

    async def first_attempt() -> str | None:
        with governed_call("call-1", "initial"):
            return await guard("open_ticket", ARGS)

    # A sync activity has no client, like this environment. The guardrail could not look up
    # the decision later, so it does not ask for one.
    with pytest.raises(RuntimeError, match="No client available"):
        await ActivityEnvironment().run(first_attempt)


class _Workflow:
    """Stands in for the client and the workflow handle the guardrail queries."""

    def __init__(self, ledger: ToolApprovalLedger) -> None:
        self.ledger = ledger
        self.queries: list[tuple[str, str | None, str]] = []
        self._asked: tuple[str, str | None] = ("", None)

    def get_workflow_handle(
        self, workflow_id: str, *, run_id: str | None = None
    ) -> _Workflow:
        self._asked = (workflow_id, run_id)
        return self

    async def query(
        self, query: str, *, result_type: type[ToolApprovalLedger]
    ) -> ToolApprovalLedger:
        assert result_type is ToolApprovalLedger
        self.queries.append((*self._asked, query))
        return self.ledger


def _decision(
    tool_call_id: str, *, approved: bool = True, args: dict[str, Any] | None = None
) -> ToolApprovalLedger:
    """Return a ledger with one decision, made for ``open_ticket`` with ``args``."""
    key = approval_key("open_ticket", ARGS if args is None else args)
    return ToolApprovalLedger(
        decisions={
            tool_call_id: ToolApprovalDecision(
                tool_call_id, approved, "fleet-lead", approval_key=key
            )
        }
    )


@pytest.mark.parametrize(
    ("attempt_kind", "ledger", "allowed", "queries"),
    [
        pytest.param("post_approval", _decision("call-1"), True, 1, id="approved"),
        pytest.param(
            # No decision can exist yet, so the guardrail does not ask the workflow.
            "initial",
            _decision("call-1"),
            False,
            0,
            id="first-attempt",
        ),
        pytest.param(
            "post_approval",
            _decision("call-1", approved=False),
            False,
            1,
            id="denied",
        ),
        pytest.param(
            "post_approval",
            _decision("call-2"),
            False,
            1,
            id="approval-for-another-call",
        ),
        pytest.param(
            "post_approval",
            _decision("call-1", args={**ARGS, "priority": "P1"}),
            False,
            1,
            id="arguments-changed-since-the-approval",
        ),
    ],
)
async def test_only_the_approved_call_with_its_arguments_is_allowed(
    attempt_kind: str, ledger: ToolApprovalLedger, allowed: bool, queries: int
) -> None:
    guard = requires_temporal_approval(lambda name, args: True, reason=REASON)
    workflow = _Workflow(ledger)

    async def call_one() -> tuple[str | None, bool]:
        with governed_call("call-1", attempt_kind) as call:
            return await guard("open_ticket", ARGS), call.approval_required

    environment = ActivityEnvironment(client=cast(Client, cast(object, workflow)))
    # A rejection by this guardrail is marked on the call: an approval can let the call through.
    assert await environment.run(call_one) == (
        (None, False) if allowed else (REASON, True)
    )
    # The guardrail asks the run that owns the activity, and only when a decision can exist.
    info = environment.info
    assert (
        workflow.queries
        == [(info.workflow_id, info.workflow_run_id, TOOL_APPROVALS_QUERY)] * queries
    )
