"""Unit tests for the approval key and the Temporal-querying guardrail."""

from __future__ import annotations

import pytest

from temporalio.nemo_relay import approval_key, requires_temporal_approval


def test_approval_key_is_stable_and_order_insensitive() -> None:
    a = approval_key(
        "open_ticket", {"node_id": "dgx-03", "priority": "P0", "reason": "hot"}
    )
    b = approval_key(
        "open_ticket", {"reason": "hot", "priority": "P0", "node_id": "dgx-03"}
    )
    assert a == b
    assert len(a) == 32
    assert approval_key("open_ticket", {"node_id": "dgx-03", "priority": "P1"}) != a
    assert (
        approval_key(
            "other_tool", {"node_id": "dgx-03", "priority": "P0", "reason": "hot"}
        )
        != a
    )


async def test_predicate_false_allows_without_temporal() -> None:
    guard = requires_temporal_approval(lambda name, args: args.get("priority") == "P0")
    assert await guard("open_ticket", {"priority": "P1"}) is None


async def test_predicate_true_outside_activity_fails_closed() -> None:
    guard = requires_temporal_approval(lambda name, args: True)
    with pytest.raises(RuntimeError, match="inside a Temporal activity"):
        await guard("open_ticket", {"priority": "P0"})
