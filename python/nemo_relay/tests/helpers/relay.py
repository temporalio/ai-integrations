"""Test helpers safe to import from modules that define workflows (no pytest imports)."""

from __future__ import annotations

from typing import Any

from nemo_relay import subscribers


class RelayEvents:
    """Collects every NeMo Relay event emitted in this process during a test."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, event: Any) -> None:
        self.events.append(event.to_dict())

    async def flush(self) -> list[dict[str, Any]]:
        await subscribers.flush_async()
        return self.events

    def where(self, **fields: Any) -> list[dict[str, Any]]:
        return [e for e in self.events if all(e.get(k) == v for k, v in fields.items())]
