"""Durable tool-approval ledger types shared by the workflow and the Relay guardrail.

Pure standard library so it can be imported from workflow code. The ledger lives inside the
workflow (see :mod:`.workflow`); the Relay-side guardrail in :mod:`._policy` reads it through a
Temporal query before allowing a governed tool call.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

TOOL_APPROVALS_QUERY = "tool_approvals"
"""Query name returning a :class:`ToolApprovalLedger`."""

APPROVE_TOOL_UPDATE = "approve_tool"
"""Update name accepting a :class:`ToolApprovalDecision`."""


def approval_key(tool_name: str, args: Mapping[str, Any]) -> str:
    """Return the stable key identifying one governed tool call.

    It is the tool name plus the canonical JSON of the arguments bound to the activity's
    parameters. The worker computes it twice from the same arguments: when a guardrail rejects the
    call, for the workflow's ledger, and when the guardrail looks a decision up. The workflow never
    computes it from the model's tool-call JSON, which can leave out a default or hold a value the
    tool's schema coerces.
    """
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{tool_name}\n{canonical}".encode()).hexdigest()[:32]


@dataclass
class ToolApprovalDecision:
    """A human decision about a pending governed tool call (the ``approve_tool`` update payload)."""

    tool_call_id: str
    approved: bool
    approver: str
    note: str = ""
    decided_at: datetime | None = None


@dataclass
class PendingToolApproval:
    """A governed tool call that NeMo Relay rejected and that is waiting for a human."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    approval_key: str
    reason: str
    requested_at: datetime


@dataclass
class ToolApprovalLedger:
    """Snapshot returned by the ``tool_approvals`` query."""

    pending: dict[str, PendingToolApproval] = field(default_factory=dict)
    """Pending approvals keyed by ``tool_call_id``."""

    decisions: dict[str, ToolApprovalDecision] = field(default_factory=dict)
    """Decisions keyed by :func:`approval_key`."""
