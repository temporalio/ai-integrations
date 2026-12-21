"""Interceptor that maps an MCP alias (key) to a function
that resolves how we can route to the MCP server.

For activity-backed MCP (towards an upstream remote URL),
_nexus_route(...) returns None.

For MCP servers that are actually Nexus services, _nexus_route(...)
returns the service and endpoint of that Nexus service.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

from temporalio.mcp._nexus import NexusService, _registration_key
from temporalio.worker import Interceptor, WorkflowInterceptorClassInput


def _nexus_route(config: NexusService | None) -> dict[str, Any] | None:
    if config is None:
        return None
    return {
        "service": config.service,
        "endpoint": config.endpoint,
        "nexus_operation_config": config.nexus_operation_config,
    }


def _snapshot(config: NexusService | None) -> NexusService | None:
    """Return a copy of config that later edits to config do not change.

    The options dict of a NexusService can still be edited after the plugin is
    built. Building a new NexusService checks the options again and copies them.
    No other code holds the copy, so workflow routes cannot change.
    """
    if config is None:
        return None
    return NexusService(
        service=config.service,
        endpoint=config.endpoint,
        nexus_operation_config=config.nexus_operation_config,
    )


class _MCPRegistrations(Interceptor):  # pyright: ignore[reportUnusedClass]
    def __init__(self, registrations: Mapping[str, NexusService | None]) -> None:
        self._registrations = {
            name: _snapshot(config) for name, config in registrations.items()
        }

    def workflow_interceptor_class(self, input: WorkflowInterceptorClassInput) -> None:
        # The extern functions are pure configuration readers. In particular,
        # they cannot invoke factories, perform I/O or mutate worker state.
        for name, config in self._registrations.items():
            key = _registration_key(name)
            if key in input.unsafe_extern_functions:
                raise ValueError(f"MCP client {name!r} is registered more than once")
            input.unsafe_extern_functions[key] = partial(_nexus_route, config)
