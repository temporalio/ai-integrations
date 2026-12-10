"""Constants shared by the workflow-side and worker-side halves of the integration.

This module must stay free of ``nemo_relay`` imports: it is imported by :mod:`.workflow`, which
runs inside the workflow sandbox.
"""

from __future__ import annotations

RELAY_GUARDRAIL_REJECTED = "RelayGuardrailRejected"
"""``ApplicationError.type`` raised when a NeMo Relay guardrail rejects a tool or LLM call."""

RELAY_APPROVAL_REQUIRED = "RelayApprovalRequired"
"""``ApplicationError.type`` raised when the guardrail that rejects a tool call is one built with
:func:`~._policy.requires_temporal_approval`. A person's approval can let such a call through. No
approval changes a rejection of type :data:`RELAY_GUARDRAIL_REJECTED`."""

RELAY_REWRITE_UNSUPPORTED = "RelayRewriteUnsupported"
"""``ApplicationError.type`` raised when a NeMo Relay intercept rewrites a governed tool's arguments
in a way the activity cannot take: an argument added or removed, or a value that does not convert
to its parameter's type."""

CONTEXT_HEADER = "__nemo_relay_context"
"""Header carrying the Relay propagation context: ``version``, ``parent_uuid`` and ``root_uuid``,
plus the W3C ``traceparent`` and ``tracestate`` of a context that a client sent."""

TOOL_HEADER = "__nemo_relay_tool"
"""Header set on activities started through :func:`~.workflow.governed_activity_as_tool`."""
