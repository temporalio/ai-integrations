import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any

from temporalio import activity


@asynccontextmanager
async def heartbeating(
    interval: float | None = None,
    details: Callable[[], Sequence[Any]] | None = None,
) -> AsyncGenerator[None]:
    """Heartbeat in the background while the block runs.

    By default it heartbeats at half the activity's heartbeat timeout, and not at all
    without one. With ``interval``, it heartbeats every ``interval`` seconds whatever
    the timeout. With ``details``, each heartbeat carries what it returns; the details
    of the last heartbeat are what the activity's next attempt reads.

    Stopping the heartbeats on exit awaits the heartbeat task and swallows a cancel
    that arrives meanwhile. An activity that must act on every requested cancel checks
    ``activity.cancellation_details()`` after the block.
    """
    delay = interval
    if delay is None:
        heartbeat_timeout = activity.info().heartbeat_timeout
        if heartbeat_timeout:
            delay = heartbeat_timeout.total_seconds() / 2
    heartbeat_task = None
    if delay:
        heartbeat_task = asyncio.create_task(_heartbeat_every(delay, details))
    try:
        yield
    finally:
        if heartbeat_task:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass


async def _heartbeat_every(
    delay: float, details: Callable[[], Sequence[Any]] | None
) -> None:
    while True:
        await asyncio.sleep(delay)
        activity.heartbeat(*(details() if details else ()))
