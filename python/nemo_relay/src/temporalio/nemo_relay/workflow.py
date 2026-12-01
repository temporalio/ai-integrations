"""Workflow-side helpers: governed tools whose NeMo Relay rejections become durable approvals.

This module is imported by workflow code and therefore never imports ``nemo_relay``. It needs the
OpenAI Agents SDK (the ``openai-agents`` extra).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from typing import Any, Literal

from agents import FunctionTool, Tool
from agents.tool_context import ToolContext

from temporalio import workflow
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.nemo_relay._approvals import (
    APPROVE_TOOL_UPDATE,
    TOOL_APPROVALS_QUERY,
    PendingToolApproval,
    ToolApprovalDecision,
    ToolApprovalLedger,
    approval_key,
)
from temporalio.nemo_relay._errors import RELAY_GUARDRAIL_REJECTED
from temporalio.nemo_relay._governance import (
    GovernanceState,
    NextStart,
    governance_state,
)
from temporalio.openai_agents.workflow import activity_as_tool


def _install_handlers(state: GovernanceState) -> None:
    if state.handlers_installed:
        return
    state.handlers_installed = True

    def query() -> ToolApprovalLedger:
        return state.ledger

    def validator(decision: ToolApprovalDecision) -> None:
        if decision.tool_call_id not in state.ledger.pending:
            raise ValueError(
                f"No pending approval for tool_call_id {decision.tool_call_id!r}; "
                f"pending: {sorted(state.ledger.pending)}"
            )
        if not decision.approver:
            raise ValueError("approver is required")

    async def handler(decision: ToolApprovalDecision) -> ToolApprovalDecision:
        pending = state.ledger.pending.pop(decision.tool_call_id)
        # The key comes from the pending entry, so an update cannot choose what its decision
        # covers.
        recorded = replace(
            decision, decided_at=workflow.now(), approval_key=pending.approval_key
        )
        state.ledger.decisions[decision.tool_call_id] = recorded
        workflow.logger.info(
            "Governed tool %s %s by %s (%s)",
            pending.tool_name,
            "approved" if decision.approved else "denied",
            decision.approver,
            decision.note,
        )
        return recorded

    workflow.set_query_handler(TOOL_APPROVALS_QUERY, query)
    workflow.set_update_handler(APPROVE_TOOL_UPDATE, handler, validator=validator)


def _rejection(err: ActivityError) -> dict[str, Any] | None:
    """Return the details of a Relay guardrail rejection, or None for any other failure."""
    cause = err.cause
    if (
        not isinstance(cause, ApplicationError)
        or cause.type != RELAY_GUARDRAIL_REJECTED
    ):
        return None
    details: dict[str, Any] = {}
    for detail in cause.details:
        if isinstance(detail, dict):
            details.update(detail)
    if not details.get("reason"):
        details["reason"] = cause.message
    return details


def governed_activity_as_tool(
    fn: Callable[..., Any],
    *,
    approval_timeout: timedelta | None = None,
    on_deny: Literal["return_message", "raise"] = "return_message",
    **activity_options: Any,
) -> Tool:
    """Like :func:`temporalio.openai_agents.workflow.activity_as_tool`, plus durable approvals.

    When NeMo Relay rejects the tool call (a conditional-execution guardrail returned a reason), the
    workflow records a :class:`~._approvals.PendingToolApproval`, exposes it through the
    ``tool_approvals`` query, and waits durably for an ``approve_tool`` update. On approval the
    activity runs again; the Relay guardrail then finds the decision in the ledger (see
    :func:`~._policy.requires_temporal_approval`) and lets the call through.

    A decision covers one tool call. When the model makes the same call again, that call waits for
    a decision of its own.

    Args:
        fn: A ``@activity.defn`` function.
        approval_timeout: How long to wait for a human. ``None`` waits forever. On timeout the call
            is treated as denied.
        on_deny: ``"return_message"`` hands the model a denial message so the agent can adapt;
            ``"raise"`` fails the tool call.
        **activity_options: Forwarded to ``activity_as_tool`` (timeouts, retry policy, ...).
    """
    base = activity_as_tool(fn, **activity_options)
    if not isinstance(
        base, FunctionTool
    ):  # pragma: no cover - activity_as_tool always returns one
        raise TypeError("activity_as_tool did not return a FunctionTool")
    definition = getattr(fn, "__temporal_activity_definition")
    activity_name: str = definition.name
    tool_name = base.name
    original_invoke = base.on_invoke_tool

    if workflow.in_workflow():
        state = governance_state()
        state.tools_by_activity[activity_name] = tool_name
        _install_handlers(state)

    async def invoke(ctx: ToolContext[Any], input_json: str) -> Any:
        state = governance_state()
        state.tools_by_activity[activity_name] = tool_name
        _install_handlers(state)
        tool_call_id = str(workflow.uuid4())

        async def attempt(kind: Literal["initial", "post_approval"]) -> Any:
            record = NextStart(tool_name, tool_call_id, kind)
            state.next_start[activity_name] = record
            try:
                # The base tool also answers arguments that are not valid, so they are not
                # parsed here first.
                return await original_invoke(ctx, input_json)
            finally:
                # For arguments that are not valid the base tool starts no activity. Without
                # this, the next start of the activity would take the record.
                if state.next_start.get(activity_name) is record:
                    del state.next_start[activity_name]

        try:
            return await attempt("initial")
        except ActivityError as err:
            rejection = _rejection(err)
            if rejection is None:
                raise

        reason = str(rejection["reason"])
        # The guardrail compares the decision's key with the key of the arguments it sees, so the
        # ledger uses the worker's key and arguments, not the model's JSON.
        args = rejection.get("args")
        key = rejection.get("approval_key")
        if not isinstance(args, dict) or not isinstance(key, str):
            # A worker whose version of the plugin does not send them.
            args = json.loads(input_json) if input_json else {}
            key = approval_key(tool_name, args)

        workflow.logger.info(
            "NeMo Relay rejected %s (%s); waiting for human approval", tool_name, reason
        )
        state.ledger.pending[tool_call_id] = PendingToolApproval(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args=args,
            approval_key=key,
            reason=reason,
            requested_at=workflow.now(),
        )
        try:
            # The decision is for this tool call. A decision for another call does not end the
            # wait, also when that call has the same arguments.
            await workflow.wait_condition(
                lambda: tool_call_id in state.ledger.decisions, timeout=approval_timeout
            )
        except asyncio.TimeoutError:
            state.ledger.decisions[tool_call_id] = ToolApprovalDecision(
                tool_call_id=tool_call_id,
                approved=False,
                approver="timeout",
                note=f"no decision within {approval_timeout}",
                decided_at=workflow.now(),
                approval_key=key,
            )
        finally:
            # The update handler removes the entry when it records a decision. A timeout and
            # cancellation end the wait without one, and an entry left behind would still accept
            # an update.
            state.ledger.pending.pop(tool_call_id, None)
        decision = state.ledger.decisions[tool_call_id]

        if decision.approved:
            return await attempt("post_approval")

        message = f"Tool call denied by {decision.approver}: {decision.note or reason}"
        if on_deny == "raise":
            raise ApplicationError(message, type="ToolCallDenied", non_retryable=True)
        return message

    return dataclasses.replace(base, on_invoke_tool=invoke)


__all__ = ["governed_activity_as_tool"]
