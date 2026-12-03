"""Unit tests for the governed entry points a worker gets for its activities."""

from __future__ import annotations

import concurrent.futures
import inspect
import pickle
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from temporalio import activity
from temporalio.client import Client
from temporalio.common import RawValue
from temporalio.nemo_relay import NeMoRelayPlugin
from temporalio.nemo_relay._entry_points import (
    governed_activity_type,
    is_governed_activity_type,
    with_governed_entry_points,
)
from temporalio.worker import Worker, WorkerConfig
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner


@activity.defn
async def open_ticket(node_id: str, priority: str = "P2") -> str:
    """Open a ticket (test double)."""
    return f"{node_id}:{priority}"


@activity.defn
def reboot_node(node_id: str) -> str:
    """Reboot a node (test double). A sync activity."""
    return f"rebooted {node_id}"


class Fleet:
    """Activities that are methods of an instance."""

    def __init__(self, name: str) -> None:
        self.name = name

    @activity.defn
    async def drain(self, node_id: str) -> str:
        """Drain a node (test double)."""
        return f"{self.name} drained {node_id}"


@activity.defn(name="page_oncall")
class PageOncall:
    """An activity that is a callable instance."""

    async def __call__(self, team: str) -> str:
        return f"paged {team}"


@activity.defn(dynamic=True)
async def anything(args: Sequence[RawValue]) -> str:
    """Take any activity type (test double)."""
    return f"{activity.info().activity_type} with {len(args)} arguments"


def _name(fn: Callable[..., Any]) -> str | None:
    return activity._Definition.must_from_callable(fn).name


def test_activity_type_of_an_entry_point() -> None:
    assert governed_activity_type("open_ticket") == "nemo_relay.governed.open_ticket"
    assert is_governed_activity_type("nemo_relay.governed.open_ticket")
    assert not is_governed_activity_type("open_ticket")


async def test_each_named_activity_gets_an_entry_point_that_runs_it() -> None:
    registered: list[Callable[..., Any]] = [
        open_ticket,
        reboot_node,
        Fleet("west").drain,
        PageOncall(),
        anything,
    ]
    activities = with_governed_entry_points(registered)
    assert list(activities[: len(registered)]) == registered
    entry_points = activities[len(registered) :]
    # The dynamic activity has no name to make a type from.
    assert [_name(entry_point) for entry_point in entry_points] == [
        "nemo_relay.governed.open_ticket",
        "nemo_relay.governed.reboot_node",
        "nemo_relay.governed.drain",
        "nemo_relay.governed.page_oncall",
    ]
    ticket, reboot, drain, page = entry_points

    # The worker awaits an activity, or runs it on its executor, by what the callable is.
    assert [
        inspect.iscoroutinefunction(entry_point)
        or inspect.iscoroutinefunction(getattr(entry_point, "__call__"))
        for entry_point in entry_points
    ] == [True, False, True, True]
    assert await ticket("dgx-03") == "dgx-03:P2"
    assert reboot("dgx-03") == "rebooted dgx-03"
    assert await drain("dgx-03") == "west drained dgx-03"
    assert await page("fleet") == "paged fleet"

    # A guardrail gets the arguments by the names of the activity's parameters, and the worker
    # decodes them with the activity's types.
    assert inspect.signature(ticket) == inspect.signature(open_ticket)
    assert list(inspect.signature(drain).parameters) == ["node_id"]
    assert list(inspect.signature(page).parameters) == ["team"]
    definition = activity._Definition.must_from_callable(ticket)
    assert definition.arg_types == [str, str] and definition.ret_type is str


def test_a_worker_configured_twice_gets_each_entry_point_once() -> None:
    once = with_governed_entry_points([open_ticket, reboot_node])
    assert len(once) == 4
    assert list(with_governed_entry_points(once)) == list(once)
    assert list(with_governed_entry_points(None)) == []


def test_a_sync_entry_point_can_go_to_a_process_executor() -> None:
    (entry_point,) = with_governed_entry_points([reboot_node])[1:]
    # The worker pickles a sync activity that runs on a process executor.
    copy = pickle.loads(pickle.dumps(entry_point))
    assert copy("dgx-03") == "rebooted dgx-03"


async def test_the_plugin_adds_the_entry_points_to_a_worker(client: Client) -> None:
    registered: list[Callable[..., Any]] = [open_ticket, Fleet("west").drain, anything]
    config = NeMoRelayPlugin().configure_worker(
        WorkerConfig(
            client=client,
            activities=registered,
            workflow_runner=SandboxedWorkflowRunner(),
        )
    )
    assert [_name(fn) for fn in config.get("activities", [])] == [
        "open_ticket",
        "drain",
        None,
        "nemo_relay.governed.open_ticket",
        "nemo_relay.governed.drain",
    ]


async def test_a_worker_takes_the_entry_points_of_every_kind_of_activity(
    client: Client,
) -> None:
    # A worker checks each of its activities when it is built.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        async with Worker(
            client,
            task_queue=f"entry-points-{uuid.uuid4()}",
            activities=[
                open_ticket,
                reboot_node,
                Fleet("west").drain,
                PageOncall(),
                anything,
            ],
            activity_executor=executor,
            plugins=[NeMoRelayPlugin()],
        ):
            pass
