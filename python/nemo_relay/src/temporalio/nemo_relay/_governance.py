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


def governance_state() -> GovernanceState:
    """Return the running workflow's governance state, creating it on first use."""
    inst = workflow.instance()
    state = inst.__dict__.get(_STATE_ATTR)
    if state is None:
        state = GovernanceState()
        inst.__dict__[_STATE_ATTR] = state
    return state


def consume_next_start(activity_name: str) -> NextStart | None:
    """Pop the governed-tool record for the activity about to start (used by the interceptor)."""
    if not workflow.in_workflow():
        return None
    inst = workflow.instance()
    state = inst.__dict__.get(_STATE_ATTR)
    if state is None:
        return None
    return state.next_start.pop(activity_name, None)
