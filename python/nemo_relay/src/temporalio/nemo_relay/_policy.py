"""Relay guardrails that consult Temporal's durable approval ledger."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from temporalio import activity
from temporalio.nemo_relay._approvals import (
    TOOL_APPROVALS_QUERY,
    ToolApprovalLedger,
    approval_key,
)

Predicate = Callable[[str, dict[str, Any]], bool]
ReasonFn = Callable[[str, dict[str, Any]], str]


def requires_temporal_approval(
    predicate: Predicate,
    *,
    reason: str | ReasonFn | None = None,
    ledger_query: str = TOOL_APPROVALS_QUERY,
) -> Callable[[str, Any], Awaitable[str | None]]:
    """Build a Relay tool conditional-execution guardrail that needs a Temporal approval.

    The guardrail allows any call for which ``predicate(tool_name, args)`` is false. Otherwise it
    queries the workflow that owns the current activity for its
    :class:`~._approvals.ToolApprovalLedger` and allows the call only if a human approved this
    exact ``(tool_name, args)`` (see :func:`~._approvals.approval_key`). Approvals never travel in
    the call itself, so neither the model nor the activity input can forge one.

    Register it with ``nemo_relay.guardrails.register_tool_conditional_execution`` or from a Relay
    plugin's ``register`` via ``context.register_tool_conditional_execution_guardrail``.

    Args:
        predicate: ``(tool_name, args) -> bool``; true means "needs a human".
        reason: Message (or ``(tool_name, args) -> str``) returned to Relay when rejecting.
        ledger_query: Query name of the ledger (default from the workflow helpers).

    Raises:
        RuntimeError: Inside the guardrail when it does not run within an async Temporal activity
            or the query fails. Relay treats a raising conditional guardrail as a rejection (fails
            closed).
    """

    async def guardrail(tool_name: str, raw_args: Any) -> str | None:
        args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
        if not predicate(tool_name, args):
            return None
        if not activity.in_activity():
            raise RuntimeError(
                "requires_temporal_approval guardrails must run inside a Temporal activity"
            )
        info = activity.info()
        if not info.workflow_id:
            raise RuntimeError(
                "requires_temporal_approval needs a workflow-owned activity"
            )
        handle = activity.client().get_workflow_handle(
            info.workflow_id, run_id=info.workflow_run_id
        )
        ledger = await handle.query(ledger_query, result_type=ToolApprovalLedger)
        key = approval_key(tool_name, args)
        decision = ledger.decisions.get(key)
        if decision is not None and decision.approved:
            from nemo_relay import scope

            scope.event(
                "approval_verified",
                data={
                    "tool_name": tool_name,
                    "tool_call_id": decision.tool_call_id,
                    "approval_key": key,
                    "approver": decision.approver,
                    "note": decision.note,
                    "decided_at": decision.decided_at.isoformat()
                    if decision.decided_at
                    else None,
                },
            )
            return None
        if callable(reason):
            return reason(tool_name, args)
        return reason or f"human approval required for {tool_name}"

    return guardrail
