"""Unit tests for how a governed tool's arguments go to Relay and come back to the activity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pytest

from temporalio.converter import PayloadConverter
from temporalio.exceptions import ApplicationError
from temporalio.nemo_relay import RELAY_REWRITE_UNSUPPORTED
from temporalio.nemo_relay._interceptor import (
    bind_activity_args,
    unbind_activity_args,
)

CONVERTER = PayloadConverter.default


@dataclass
class Window:
    start: str
    hours: int


async def open_ticket(
    node_id: str, priority: Literal["P0", "P1"], window: Window
) -> str:
    return f"{node_id}:{priority}:{window.hours}"


async def delete_files(*paths: str) -> str:
    return f"deleted {len(paths)} files"


TYPES: list[Any] = [str, Literal["P0", "P1"], Window]
ARGS: list[Any] = ["dgx-03", "P0", Window("02:00", 2)]
BOUND = {
    "node_id": "dgx-03",
    "priority": "P0",
    "window": {"start": "02:00", "hours": 2},
}


def _unbind(rewritten: Any) -> list[Any]:
    return list(
        unbind_activity_args(open_ticket, ARGS, BOUND, rewritten, TYPES, CONVERTER)
    )


def test_arguments_relay_left_alone_are_the_activitys_own() -> None:
    assert bind_activity_args(open_ticket, ARGS) == BOUND
    # Relay hands the tool an equal copy of what it got.
    unchanged = unbind_activity_args(
        open_ticket, ARGS, BOUND, dict(BOUND), TYPES, CONVERTER
    )
    assert unchanged is ARGS


def test_a_rewritten_value_gets_the_type_of_its_parameter() -> None:
    rewritten = _unbind(
        {**BOUND, "priority": "P1", "window": {"start": "04:00", "hours": 1}}
    )
    assert rewritten == ["dgx-03", "P1", Window("04:00", 1)]
    assert isinstance(rewritten[2], Window)


@pytest.mark.parametrize(
    ("rewritten", "detail"),
    [
        (
            {**BOUND, "priority": "P9"},
            "the new value of priority is not of the parameter's type",
        ),
        (
            {**BOUND, "window": "tonight"},
            "the new value of window is not of the parameter's type",
        ),
        ({**BOUND, "trace_id": "req-123"}, "it added trace_id"),
        ({"node_id": "dgx-03", "priority": "P0"}, "it removed window"),
        (["dgx-03", "P0"], "the arguments are no longer a JSON object"),
    ],
)
def test_a_rewrite_the_activity_cannot_take_is_refused(
    rewritten: Any, detail: str
) -> None:
    with pytest.raises(ApplicationError) as refused:
        _unbind(rewritten)
    assert refused.value.type == RELAY_REWRITE_UNSUPPORTED
    assert refused.value.non_retryable
    assert detail in refused.value.message


def test_the_arguments_of_star_args_are_rewritten_as_a_list() -> None:
    args = ["/tmp/scratch", "/prod/db"]
    bound = bind_activity_args(delete_files, args)
    assert bound == {"paths": args}
    kept = unbind_activity_args(
        delete_files, args, bound, {"paths": ["/tmp/scratch"]}, None, CONVERTER
    )
    assert list(kept) == ["/tmp/scratch"]
    with pytest.raises(ApplicationError, match="paths is no longer a list"):
        unbind_activity_args(
            delete_files, args, bound, {"paths": "/tmp/scratch"}, None, CONVERTER
        )
