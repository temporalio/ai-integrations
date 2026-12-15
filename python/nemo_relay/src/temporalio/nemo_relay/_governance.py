"""Per-run governance state shared by the interceptor and the OpenAI Agents helpers.

Kept apart from :mod:`.workflow` so the interceptor does not import the OpenAI Agents SDK. This
module runs in Workflow code and therefore never imports ``nemo_relay``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from temporalio import workflow
from temporalio.nemo_relay._approvals import ToolApprovalLedger

_STATE_ATTR = "__nemo_relay_governance"


@dataclass
class NextStart:
    """The governed tool call that the next start of an activity belongs to."""

    tool_name: str
    tool_call_id: str
    attempt_kind: Literal["initial", "post_approval"]


@dataclass
class GovernanceState:
    """Per-workflow-run governance state, stored on the workflow instance."""

    ledger: ToolApprovalLedger = field(default_factory=ToolApprovalLedger)
    tools_by_activity: dict[str, str] = field(default_factory=dict)
    next_start: dict[str, NextStart] = field(default_factory=dict)
    handlers_installed: bool = False
    interceptor_present: bool = False
    """Set by the plugin's workflow interceptor. Without the interceptor a governed tool's
    activity would start under its own type and with no tool header, and no guardrail would see
    it."""


def governance_state() -> GovernanceState:
    """Return the running workflow's governance state, creating it on first use."""
    inst = workflow.instance()
    state = inst.__dict__.get(_STATE_ATTR)
    if state is None:
        state = GovernanceState()
        inst.__dict__[_STATE_ATTR] = state
    return state


def mark_interceptor_present() -> None:
    """Record on the running workflow that the plugin's interceptor is in place."""
    inst = workflow.instance()
    # A workflow class without __dict__ cannot hold the state, and so cannot use governed tools.
    if hasattr(inst, "__dict__"):
        governance_state().interceptor_present = True


def consume_next_start(activity_name: str) -> NextStart | None:
    """Pop the governed-tool record for the activity about to start (used by the interceptor)."""
    if not workflow.in_workflow():
        return None
    inst = workflow.instance()
    state = inst.__dict__.get(_STATE_ATTR)
    if state is None:
        return None
    return state.next_start.pop(activity_name, None)
