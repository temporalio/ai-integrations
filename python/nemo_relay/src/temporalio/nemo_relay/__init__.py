"""NVIDIA NeMo Relay integration for Temporal.

Runs every LLM call and every governed tool call of a Temporal-hosted agent through NeMo Relay's
middleware pipeline (guardrails, PII redaction, pricing, ATOF/OpenTelemetry export) while Temporal
provides durability. One Relay trajectory spans all activities, workers and retries of a workflow
run, and a Relay guardrail rejection becomes a durable human-approval step instead of a failure.

The trajectory does not depend on the agent framework: the plugin alone links the activities of a
LangGraph graph or of plain workflow code. ``relay_openai_client`` and
:mod:`temporalio.nemo_relay.workflow` need the ``openai-agents`` extra.

Installed from the ``temporalio-nemo-relay`` distribution as ``temporalio.nemo_relay``.
"""

from temporalio.nemo_relay._approvals import (
    APPROVE_TOOL_UPDATE,
    TOOL_APPROVALS_QUERY,
    PendingToolApproval,
    ToolApprovalDecision,
    ToolApprovalLedger,
    approval_key,
)
from temporalio.nemo_relay._errors import (
    CONTEXT_HEADER,
    RELAY_APPROVAL_REQUIRED,
    RELAY_GUARDRAIL_REJECTED,
    RELAY_REWRITE_UNSUPPORTED,
    TOOL_HEADER,
)
from temporalio.nemo_relay._interceptor import NeMoRelayInterceptor
from temporalio.nemo_relay._plugin import NeMoRelayPlugin
from temporalio.nemo_relay._policy import requires_temporal_approval
from temporalio.nemo_relay._transport import RelayHttpxTransport, relay_openai_client

__all__ = [
    "APPROVE_TOOL_UPDATE",
    "CONTEXT_HEADER",
    "RELAY_APPROVAL_REQUIRED",
    "RELAY_GUARDRAIL_REJECTED",
    "RELAY_REWRITE_UNSUPPORTED",
    "TOOL_APPROVALS_QUERY",
    "TOOL_HEADER",
    "NeMoRelayInterceptor",
    "NeMoRelayPlugin",
    "PendingToolApproval",
    "RelayHttpxTransport",
    "ToolApprovalDecision",
    "ToolApprovalLedger",
    "approval_key",
    "relay_openai_client",
    "requires_temporal_approval",
]
