"""Relay guardrails that consult Temporal's durable approval ledger."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from temporalio import activity
from temporalio.nemo_relay._approvals import (
    TOOL_APPROVALS_QUERY,
    ToolApprovalLedger,
    approval_key,
)

Predicate = Callable[[str, dict[str, Any]], bool]
ReasonFn = Callable[[str, dict[str, Any]], str]


@dataclass
class _GovernedCall:
    tool_call_id: str
    attempt_kind: str
    approval_required: bool = False
    """Set by a :func:`requires_temporal_approval` guardrail when it rejects the call. Relay stops
    at the first guardrail that rejects, so the rejection it reports is that guardrail's."""


_GOVERNED_CALL: ContextVar[_GovernedCall | None] = ContextVar(
    "nemo_relay_governed_call", default=None
)


@contextmanager
def governed_call(tool_call_id: str, attempt_kind: str) -> Generator[_GovernedCall]:
    """Mark the code inside as one attempt of a governed tool call (the interceptor does this).

    A guardrail built with :func:`requires_temporal_approval` reads it to know which tool call it
    is asked about, and records on it that the call needs an approval.
    """
    call = _GovernedCall(tool_call_id, attempt_kind)
    token = _GOVERNED_CALL.set(call)
    try:
        yield call
    finally:
        _GOVERNED_CALL.reset(token)


def requires_temporal_approval(
    predicate: Predicate,
    *,
    reason: str | ReasonFn | None = None,
    ledger_query: str = TOOL_APPROVALS_QUERY,
) -> Callable[[str, Any], Awaitable[str | None]]:
    """Build a Relay tool conditional-execution guardrail that needs a Temporal approval.

    The guardrail allows any call for which ``predicate(tool_name, args)`` is false. Otherwise it
    rejects the first attempt of the tool call. On the attempt that follows a decision it queries
    the workflow that owns the current activity for its :class:`~._approvals.ToolApprovalLedger`
    and allows the call only if a human approved this tool call, and only with the arguments the
    decision was made for (see :func:`~._approvals.approval_key`). An approval covers one tool
    call, the retries of its activity included. Approvals never travel in the call itself, so
    neither the model nor the activity input can forge one.

    A rejection by this guardrail fails the activity with an ``ApplicationError`` of type
    ``RelayApprovalRequired``, and the workflow then asks a person. A rejection by any other
    guardrail has the type ``RelayGuardrailRejected``, and nobody is asked. Relay runs guardrails
    in the order of their priority and stops at the first one that rejects. Give a guardrail that
    no approval can change a lower priority number than this one, or a person is asked about a
    call that is rejected after the approval.

    Register it with ``nemo_relay.guardrails.register_tool_conditional_execution`` or from a Relay
    plugin's ``register`` via ``context.register_tool_conditional_execution_guardrail``.

    Args:
        predicate: ``(tool_name, args) -> bool``; true means "needs a human".
        reason: Message (or ``(tool_name, args) -> str``) returned to Relay when rejecting.
        ledger_query: Query name of the ledger (default from the workflow helpers).

    Raises:
        RuntimeError: Inside the guardrail when it does not run within an async Temporal activity,
            or when the tool call was not started by ``governed_activity_as_tool`` and so has no
            approval to look up. A failed query raises its own error. Relay does not run the tool
            when a conditional guardrail raises (it fails closed).
    """

    def needs_approval(
        call: _GovernedCall, tool_name: str, args: dict[str, Any]
    ) -> str:
        call.approval_required = True
        if callable(reason):
            return reason(tool_name, args)
        return reason or f"human approval required for {tool_name}"

    async def guardrail(tool_name: str, raw_args: Any) -> str | None:
        args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
        if not predicate(tool_name, args):
            return None
        if not activity.in_activity():
            raise RuntimeError(
                "requires_temporal_approval guardrails must run inside a Temporal activity"
            )
        call = _GOVERNED_CALL.get()
        if call is None:
            raise RuntimeError(
                "requires_temporal_approval needs a tool call started by "
                "governed_activity_as_tool"
            )
        # A sync activity has no client, and this raises. It does so on the first attempt too,
        # before a person is asked for a decision that could not be looked up.
        client = activity.client()
        if call.attempt_kind != "post_approval":
            # The workflow takes a decision only for a call it has seen rejected, so the first
            # attempt has none to look up.
            return needs_approval(call, tool_name, args)
        info = activity.info()
        if not info.workflow_id:
            raise RuntimeError(
                "requires_temporal_approval needs a workflow-owned activity"
            )
        handle = client.get_workflow_handle(
            info.workflow_id, run_id=info.workflow_run_id
        )
        ledger = await handle.query(ledger_query, result_type=ToolApprovalLedger)
        key = approval_key(tool_name, args)
        decision = ledger.decisions.get(call.tool_call_id)
        # The decision must be for this tool call, and for the arguments the call has now.
        if decision is None or not decision.approved or decision.approval_key != key:
            return needs_approval(call, tool_name, args)

        from nemo_relay import scope

        scope.event(
            "approval_verified",
            data={
                "tool_name": tool_name,
                "tool_call_id": call.tool_call_id,
                "approval_key": key,
                "approver": decision.approver,
                "note": decision.note,
                "decided_at": decision.decided_at.isoformat()
                if decision.decided_at
                else None,
            },
        )
        return None

    return guardrail
