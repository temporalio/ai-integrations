"""Temporal Integration for ADK.

This module provides the necessary components to run ADK Agents within Temporal Workflows.
"""

from typing import TYPE_CHECKING, Any

from temporalio.google_adk._hitl import (
    HitlRequest,
    hitl_confirmation_response,
    hitl_input_response,
    pending_hitl_requests,
)
from temporalio.google_adk._model import TemporalModel
from temporalio.google_adk._plugin import (
    GoogleAdkPlugin,
)

if TYPE_CHECKING:
    from temporalio.google_adk._mcp import (
        TemporalMcpToolSet,
        TemporalMcpToolSetProvider,
        TemporalStatefulMcpToolSet,
        TemporalStatefulMcpToolSetProvider,
    )
    from temporalio.google_adk._nexus_mcp import TemporalNexusMcpToolSet

__all__ = [
    "GoogleAdkPlugin",
    "HitlRequest",
    "TemporalMcpToolSet",
    "TemporalMcpToolSetProvider",
    "TemporalNexusMcpToolSet",
    "TemporalStatefulMcpToolSet",
    "TemporalStatefulMcpToolSetProvider",
    "TemporalModel",
    "hitl_confirmation_response",
    "hitl_input_response",
    "pending_hitl_requests",
]


def _nexus_dependencies_present() -> bool:
    try:
        import mcp  # noqa: F401  # pyright: ignore[reportUnusedImport]

        import temporalio.nexusmcp.workflow  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError:
        return False
    return True


def __getattr__(name: str) -> Any:
    """Load MCP toolsets only when the optional MCP integration is used."""
    if name in {
        "TemporalMcpToolSet",
        "TemporalMcpToolSetProvider",
        "TemporalStatefulMcpToolSet",
        "TemporalStatefulMcpToolSetProvider",
    }:
        from temporalio.google_adk import _mcp

        return getattr(_mcp, name)
    if name == "TemporalNexusMcpToolSet":
        try:
            from temporalio.google_adk import _nexus_mcp
        except ImportError as error:
            # Without mcp, ADK's mcp_tool package hides the missing module and
            # raises ImportError for its own names, so check the dependencies.
            if _nexus_dependencies_present():
                raise
            raise ImportError(
                "TemporalNexusMcpToolSet needs the temporalio-nexus-mcp package. "
                "Install it with the nexus extra: temporalio-google-adk[nexus]"
            ) from error
        return _nexus_mcp.TemporalNexusMcpToolSet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
