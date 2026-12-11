"""Workflow-safe configuration for Nexus-backed MCP tools."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic_core import core_schema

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

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: Any
    ) -> "core_schema.CoreSchema":
        """Validate a NexusService as an instance check only.

        Pydantic cannot build a schema from the fields, because the options
        type is defined only for type checkers and holds workflow.EventGroup.
        """
        from pydantic_core import core_schema

        return core_schema.is_instance_schema(cls)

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
            if not isinstance(self.nexus_operation_config, Mapping):
                raise ValueError("nexus_operation_config must be a dict")
            # workflow.create_event_group() needs a running workflow, so event
            # groups cannot exist when the plugin is built. An empty list is
            # also rejected, because the caller can add to it later.
            if self.nexus_operation_config.get("event_groups") is not None:
                raise ValueError(
                    "NexusService does not support event_groups; set them in the "
                    "nexus_operation_config of TemporalMCPClient, list_tools or "
                    "call_tool"
                )
            problem = _nexus_operation_config_error(self.nexus_operation_config)
            if problem:
                raise ValueError(problem)
            # Copy the options, so a later change to the caller's dict does not
            # change the registration.
            object.__setattr__(
                self,
                "nexus_operation_config",
                NexusOperationConfig(**self.nexus_operation_config),
            )


def _registration_key(name: str) -> str:  # pyright: ignore[reportUnusedFunction]
    return f"temporalio.mcp.registration.{name}"


_TIMEOUT_KEYS = (
    "schedule_to_close_timeout",
    "schedule_to_start_timeout",
    "start_to_close_timeout",
)


def _nexus_operation_config_error(config: Any) -> str | None:  # pyright: ignore[reportUnusedFunction]
    """Return why config is not valid, or None if it is valid.

    config is Any because workflows can build it from runtime data. The SDK
    checks the values only when the workflow schedules the operation.
    The server rejects a negative timeout in the schedule command. Both fail
    the Workflow Task, and each retry fails the same way.
    """
    from temporalio import workflow
    from temporalio.nexusmcp.workflow import NexusOperationConfig

    if not isinstance(config, Mapping):
        return "nexus_operation_config must be a dict"
    # str() makes keys of mixed types sortable.
    unknown = sorted(
        str(key) for key in set(config) - NexusOperationConfig.__optional_keys__
    )
    if unknown:
        return "unknown Nexus operation config keys: " + ", ".join(unknown)
    for key in _TIMEOUT_KEYS:
        value = config.get(key)
        if value is not None and (
            not isinstance(value, timedelta) or value < timedelta(0)
        ):
            return f"{key} must be a timedelta that is not negative, or None"
    summary = config.get("summary")
    if summary is not None and not isinstance(summary, str):
        return "summary must be a str or None"
    if "cancellation_type" in config and not isinstance(
        config["cancellation_type"], workflow.NexusOperationCancellationType
    ):
        return "cancellation_type must be a NexusOperationCancellationType"
    event_groups = config.get("event_groups")
    if event_groups is not None and (
        isinstance(event_groups, (str, bytes))
        or not isinstance(event_groups, Sequence)
        or not all(isinstance(group, workflow.EventGroup) for group in event_groups)
    ):
        return (
            "event_groups must be a sequence of event groups from "
            "workflow.create_event_group(), or None"
        )
    return None
