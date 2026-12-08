"""Governed entry points: the activity types that governed tool calls are scheduled on.

A worker that has the plugin registers a second activity type for each of its activities. It runs
the same function, and the interceptor runs it through NeMo Relay.
:func:`~.workflow.governed_activity_as_tool` schedules that type instead of the activity's own, so
a worker that has the activity but not the plugin cannot run a governed call: it fails the task
as not registered, and Temporal retries it until a worker with the plugin takes it, as long as the
activity's retry policy and timeouts allow.

A dynamic activity is the exception. It takes every type that its worker does not have by name,
so a worker without the plugin that has one must not poll the task queue of a governed tool, or
its dynamic activity must refuse the types that start with :data:`GOVERNED_ACTIVITY_PREFIX`.

Workflow-side code uses this module, so it never imports ``nemo_relay``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

from temporalio import activity

GOVERNED_ACTIVITY_PREFIX = "nemo_relay.governed."
"""What the activity type of a governed entry point starts with. The activity's name follows."""

_DEFINITION_ATTR = "__temporal_activity_definition"


def governed_activity_type(activity_name: str) -> str:
    """Return the activity type of the governed entry point of ``activity_name``."""
    return GOVERNED_ACTIVITY_PREFIX + activity_name


def is_governed_activity_type(activity_type: str) -> bool:
    """Return whether ``activity_type`` is a governed entry point."""
    return activity_type.startswith(GOVERNED_ACTIVITY_PREFIX)


class _EntryPoint:
    """Runs a registered activity under the activity type of its governed entry point."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        # inspect.signature follows __wrapped__, so the entry point has the activity's parameters.
        self.__wrapped__ = fn

    def __reduce__(self) -> tuple[type[_EntryPoint], tuple[Callable[..., Any]]]:
        # A process executor pickles the entry point to run it. The definition stays behind: the
        # worker reads it when it starts, and its types need not be picklable.
        return type(self), (self.__wrapped__,)


# The worker decides from the callable itself, not from the definition, whether to await it, so a
# sync and an async activity each need a __call__ of their own kind.
class _SyncEntryPoint(_EntryPoint):
    def __call__(self, *args: Any) -> Any:
        return self.__wrapped__(*args)


class _AsyncEntryPoint(_EntryPoint):
    async def __call__(self, *args: Any) -> Any:
        return await self.__wrapped__(*args)


def with_governed_entry_points(
    activities: Sequence[Callable[..., Any]] | None,
) -> Sequence[Callable[..., Any]]:
    """Return a worker's activities plus a governed entry point for each one.

    A dynamic activity gets none, because it has no name to make the type from. Activities that
    another plugin adds after this one get none either.
    """
    activities = list(activities or [])
    definitions = [activity._Definition.from_callable(fn) for fn in activities]
    taken = {definition.name for definition in definitions if definition is not None}
    entry_points: list[Callable[..., Any]] = []
    for fn, definition in zip(activities, definitions):
        if definition is None or definition.name is None:
            continue
        if is_governed_activity_type(definition.name):
            continue
        name = governed_activity_type(definition.name)
        if name in taken:
            # The plugin has configured this worker before.
            continue
        taken.add(name)
        entry_point = (_AsyncEntryPoint if definition.is_async else _SyncEntryPoint)(fn)
        setattr(
            entry_point, _DEFINITION_ATTR, dataclasses.replace(definition, name=name)
        )
        entry_points.append(entry_point)
    return [*activities, *entry_points]
