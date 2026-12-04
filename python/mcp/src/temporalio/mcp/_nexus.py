"""Workflow-safe configuration for Nexus-backed MCP tools."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class NexusService:
    """Register a Nexus service as a named workflow MCP client.

    This assumes that the service exposes a ``list_tools`` operation and
    one Nexus operation per tool. Calls run directly in the workflow through
    ``NexusMCPClient``.

    Prompts, resources, and request metadata are unsupported.

    Keep the registration stable for in-flight workflows. Use a new name or
    Worker Deployment Versioning when changing an existing registration's
    transport, service or endpoint.

    Args:
        service: Nexus service name.
        endpoint: Nexus endpoint name.
    """

    service: str
    endpoint: str

    def __post_init__(self) -> None:
        """Reject missing destinations at plugin construction."""
        if not self.service.strip() or not self.endpoint.strip():
            raise ValueError("Nexus service and endpoint are required")


def _registration_key(name: str) -> str:  # pyright: ignore[reportUnusedFunction]
    return f"temporalio.mcp.registration.{name}"
