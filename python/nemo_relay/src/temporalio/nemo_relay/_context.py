"""Relay propagation context <-> Temporal header helpers.

Workflow code only needs :func:`context_header_payload` and :func:`context_from_headers`, which
use plain dictionaries. :func:`scope_stack_from_headers` imports ``nemo_relay`` lazily and is only
called from activities and clients.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import temporalio.api.common.v1
import temporalio.converter
from temporalio.nemo_relay._errors import CONTEXT_HEADER, TOOL_HEADER

if TYPE_CHECKING:
    from nemo_relay import ScopeStack

_CONVERTER = temporalio.converter.PayloadConverter.default


def propagation_context(parent_uuid: str, root_uuid: str) -> dict[str, Any]:
    """Build the Relay propagation context wire dict (no ``nemo_relay`` import)."""
    return {"version": 1, "parent_uuid": parent_uuid, "root_uuid": root_uuid}


def with_header(
    headers: Mapping[str, temporalio.api.common.v1.Payload], key: str, value: Any
) -> dict[str, temporalio.api.common.v1.Payload]:
    """Return a copy of ``headers`` with ``key`` set to the payload-encoded ``value``."""
    return {**headers, key: _CONVERTER.to_payload(value)}


def header_value(
    headers: Mapping[str, temporalio.api.common.v1.Payload], key: str
) -> dict[str, Any] | None:
    """Decode a header previously set with :func:`with_header`."""
    payload = headers.get(key)
    if payload is None:
        return None
    value = _CONVERTER.from_payload(payload)
    return value if isinstance(value, dict) else None


def context_from_headers(
    headers: Mapping[str, temporalio.api.common.v1.Payload],
) -> dict[str, Any] | None:
    """Return the Relay propagation context dict carried in ``headers``, if any."""
    return header_value(headers, CONTEXT_HEADER)


def tool_from_headers(
    headers: Mapping[str, temporalio.api.common.v1.Payload],
) -> dict[str, Any] | None:
    """Return the governed-tool record carried in ``headers``, if any."""
    return header_value(headers, TOOL_HEADER)


def scope_stack_from_headers(
    headers: Mapping[str, temporalio.api.common.v1.Payload],
) -> ScopeStack | None:
    """Create an isolated Relay scope stack from the context header (worker side only)."""
    import json

    import nemo_relay

    ctx = context_from_headers(headers)
    if ctx is None:
        return None
    propagation = nemo_relay.PropagationContext.from_json(json.dumps(ctx))
    return nemo_relay.create_scope_stack_from_propagation(propagation)
