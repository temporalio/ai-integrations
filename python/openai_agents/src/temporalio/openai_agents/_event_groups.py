"""Event Group scopes for OpenAI Agents runs in a workflow."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from temporalio import workflow

_PATCH = "openai-agents-event-groups"
_TURN_COUNTER = "_temporal_openai_agents_event_group_turn"


@dataclass
class _Turn:
    id: str
    model_calls: int = 0
    model_scope: ExitStack = field(default_factory=ExitStack)

    def start_model_call(self) -> None:
        self.model_scope.close()
        self.model_calls += 1
        group = workflow.create_event_group(
            f"{self.id}/model/{self.model_calls}",
            label=f"Model + tools {self.model_calls}",
        )
        self.model_scope.enter_context(group.scope())


_current_turn: ContextVar[_Turn | None] = ContextVar(
    "temporal_openai_agents_event_group_turn", default=None
)


@contextmanager
def turn_scope(*, resumed: bool) -> Generator[_Turn | None, None, None]:
    """Scope a runner invocation and any tasks it creates to the same turn."""
    # Keep historical runs on the original path, including runs still in progress.
    if not workflow.patched(_PATCH):
        yield None
        return

    # The SDK uses a separate event loop for each workflow instance, shared by its
    # concurrent runs. A counter avoids consuming the workflow's random stream.
    loop = asyncio.get_running_loop()
    number = getattr(loop, _TURN_COUNTER, 0) + 1
    setattr(loop, _TURN_COUNTER, number)
    turn = _Turn(f"openai-agents/turn/{number}")
    label = f"Resumed turn {number}" if resumed else f"Turn {number}"
    token = _current_turn.set(turn)
    try:
        with workflow.create_event_group(turn.id, label=label).scope():
            yield turn
    finally:
        _current_turn.reset(token)


def start_model_call() -> None:
    """Start a group in the SDK task that calls the model and dispatches its tools."""
    if (turn := _current_turn.get()) is not None:
        # The first non-streaming iteration can run in a separate task. Closing its
        # scope from the next iteration is safe: EventGroup.scope handles unwinding
        # in a different context, and that iteration's task has already finished.
        turn.start_model_call()
