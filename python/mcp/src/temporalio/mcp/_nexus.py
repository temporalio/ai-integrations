"""Workflow-safe configuration for Nexus-backed MCP tools."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from temporalio.nexusmcp.workflow import NexusOperationConfig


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
        nexus_operation_config: Default options for the Nexus operations of
            this service. The ``nexus_operation_config`` of
            ``TemporalMCPClient`` overrides them key by key.
    """

    service: str
    endpoint: str
    nexus_operation_config: "NexusOperationConfig | None" = None

    def __post_init__(self) -> None:
        """Reject missing destinations and unsupported options at plugin construction."""
        if not self.service.strip() or not self.endpoint.strip():
            raise ValueError("Nexus service and endpoint are required")
        try:
            # Imported here because this module loads in workflow code, and the
            # connector is an optional dependency.
            from temporalio.nexusmcp.workflow import NexusOperationConfig
        except ImportError as error:
            raise ImportError(
                "NexusService needs the temporalio-nexus-mcp package. Install "
                "it with the nexus extra: temporalio-mcp[nexus]"
            ) from error
        if self.nexus_operation_config is not None:
            unknown = _unknown_nexus_operation_config_keys(self.nexus_operation_config)
            if unknown:
                raise ValueError(
                    "unknown Nexus operation config keys: " + ", ".join(unknown)
                )
            # workflow.create_event_group() needs a running workflow, so event
            # groups cannot exist when the plugin is built.
            if self.nexus_operation_config.get("event_groups"):
                raise ValueError(
                    "NexusService does not support event_groups; set them in the "
                    "nexus_operation_config of TemporalMCPClient, list_tools or "
                    "call_tool"
                )
            # Copy the options, so a later change to the caller's dict does not
            # change the registration.
            object.__setattr__(
                self,
                "nexus_operation_config",
                NexusOperationConfig(**self.nexus_operation_config),
            )


def _registration_key(name: str) -> str:  # pyright: ignore[reportUnusedFunction]
    return f"temporalio.mcp.registration.{name}"


def _unknown_nexus_operation_config_keys(config: "NexusOperationConfig") -> list[str]:
    """Return the sorted keys of config that NexusOperationConfig does not have."""
    from temporalio.nexusmcp.workflow import NexusOperationConfig

    return sorted(set(config) - NexusOperationConfig.__optional_keys__)
