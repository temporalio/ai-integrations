"""Constants shared by the workflow-side and worker-side halves of the integration.

This module must stay free of ``nemo_relay`` imports: it is imported by :mod:`.workflow`, which
runs inside the workflow sandbox.
"""

from __future__ import annotations

RELAY_GUARDRAIL_REJECTED = "RelayGuardrailRejected"
"""``ApplicationError.type`` raised when a NeMo Relay guardrail rejects a tool or LLM call."""

CONTEXT_HEADER = "__nemo_relay_context"
"""Header carrying the Relay propagation context (``{"version", "parent_uuid", "root_uuid"}``)."""

TOOL_HEADER = "__nemo_relay_tool"
"""Header set on activities started through :func:`~.workflow.governed_activity_as_tool`."""
