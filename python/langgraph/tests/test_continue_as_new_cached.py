"""Test Graph API continue-as-new with task result caching.

Verifies that node results are cached across continue-as-new boundaries,
so nodes don't re-execute when the graph is re-invoked with the same state.
"""

import asyncio
import operator
import os
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from numbers import Number
from types import SimpleNamespace
from typing import Annotated, Any
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph._internal._runnable import (  # pyright: ignore[reportMissingTypeStubs]
    RunnableCallable,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.func import (  # pyright: ignore[reportMissingTypeStubs]
    entrypoint as lg_entrypoint,
)
from langgraph.graph import (  # pyright: ignore[reportMissingTypeStubs]
    END,
    START,
    StateGraph,
)
from langgraph.types import Command, Send, interrupt
from typing_extensions import TypedDict

from temporalio import workflow
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.langgraph import LangGraphPlugin, cache, graph
from temporalio.langgraph._activity import ActivityOutput, wrap_execute_activity
from temporalio.langgraph._interceptor import _workflow_graphs
from temporalio.langgraph._task_cache import (
    _RUN_CACHE,
    _RunCache,
    cache_key,
    cache_lookup,
    cache_put,
    call_scope,
    get_task_cache,
    invocation_scope,
    occurrence_key,
    release,
    set_task_cache,
)
from temporalio.langgraph._workflow import (
    scope_router,
    track_invocations,
    wrap_workflow,
)
from temporalio.worker import Worker

# Track execution counts to verify caching
_execution_counts: dict[str, int] = {}


def _reset():
    _execution_counts.clear()


class Fan(TypedDict):
    items: Annotated[list[int], operator.add]


class State(TypedDict):
    value: int


async def multiply_by_3(state: State) -> dict[str, int]:
    _execution_counts["multiply"] = _execution_counts.get("multiply", 0) + 1
    return {"value": state["value"] * 3}


async def add_100(state: State) -> dict[str, int]:
    _execution_counts["add"] = _execution_counts.get("add", 0) + 1
    return {"value": state["value"] + 100}


async def double(state: State) -> dict[str, int]:
    _execution_counts["double"] = _execution_counts.get("double", 0) + 1
    return {"value": state["value"] * 2}


@dataclass
class GraphContinueAsNewInput:
    value: int
    cache: dict[str, Any] | None = None
    phase: int = 1  # 1, 2, 3 — continues-as-new after phases 1 and 2


@workflow.defn
class GraphContinueAsNewWorkflow:
    """Runs a 3-node graph, continuing-as-new after each phase.

    Phase 1: runs graph (all 3 nodes execute), continues-as-new with cache.
    Phase 2: runs graph again with same input (all 3 cached), continues-as-new.
    Phase 3: runs graph again with same input (all 3 cached), returns result.

    Without caching: each node executes 3 times.
    With caching: each node executes once (first run), cached for phases 2 & 3.
    """

    @workflow.run
    async def run(self, input_data: GraphContinueAsNewInput) -> dict[str, int]:
        app = graph("cached-graph", cache=input_data.cache).compile()
        result = await app.ainvoke({"value": input_data.value})

        if input_data.phase < 3:
            workflow.continue_as_new(
                GraphContinueAsNewInput(
                    value=input_data.value,
                    cache=cache(),
                    phase=input_data.phase + 1,
                )
            )

        return result


async def test_graph_continue_as_new_cached(client: Client):
    """Each node executes once despite 3 continue-as-new cycles.

    Graph: multiply_by_3 -> add_100 -> double
    Input 10: 10 * 3 = 30 -> 30 + 100 = 130 -> 130 * 2 = 260
    """
    _reset()

    metadata = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=10),
    }
    g = StateGraph(State)
    g.add_node("multiply_by_3", multiply_by_3, metadata=metadata)
    g.add_node("add_100", add_100, metadata=metadata)
    g.add_node("double", double, metadata=metadata)
    g.add_edge(START, "multiply_by_3")
    g.add_edge("multiply_by_3", "add_100")
    g.add_edge("add_100", "double")

    task_queue = f"graph-cached-{uuid4()}"

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[GraphContinueAsNewWorkflow],
        plugins=[LangGraphPlugin(graphs={"cached-graph": g})],
    ):
        result = await client.execute_workflow(
            GraphContinueAsNewWorkflow.run,
            GraphContinueAsNewInput(value=10),
            id=f"graph-cached-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=60),
        )

    # 10 * 3 = 30 -> + 100 = 130 -> * 2 = 260
    assert result == {"value": 260}

    # Each node should execute exactly once — phases 2 and 3 use cached results.
    assert _execution_counts.get("multiply", 0) == 1, (
        f"multiply executed {_execution_counts.get('multiply', 0)} times, expected 1"
    )
    assert _execution_counts.get("add", 0) == 1, (
        f"add executed {_execution_counts.get('add', 0)} times, expected 1"
    )
    assert _execution_counts.get("double", 0) == 1, (
        f"double executed {_execution_counts.get('double', 0)} times, expected 1"
    )


class FanOutState(TypedDict):
    items: list[str]
    results: Annotated[list[str], operator.add]


class ItemState(TypedDict):
    item: str


async def dispatch(state: FanOutState) -> Command:
    _execution_counts["dispatch"] = _execution_counts.get("dispatch", 0) + 1
    return Command(goto=[Send("upper", {"item": item}) for item in state["items"]])


async def upper(state: ItemState) -> dict[str, list[str]]:
    key = f"upper:{state['item']}"
    _execution_counts[key] = _execution_counts.get(key, 0) + 1
    return {"results": [state["item"].upper()]}


@dataclass
class FanOutContinueAsNewInput:
    items: list[str]
    cache: dict[str, Any] | None = None
    phase: int = 1


@workflow.defn
class FanOutContinueAsNewWorkflow:
    """Runs a Command(goto=Send) fan-out, continuing-as-new once with the cache."""

    @workflow.run
    async def run(self, input_data: FanOutContinueAsNewInput) -> dict[str, Any]:
        app = graph("cached-fan-out", cache=input_data.cache).compile()
        result = await app.ainvoke({"items": input_data.items, "results": []})

        if input_data.phase < 2:
            workflow.continue_as_new(
                FanOutContinueAsNewInput(items=input_data.items, cache=cache(), phase=2)
            )

        return result


async def test_graph_continue_as_new_cached_command_send(client: Client):
    """A cached Command(goto=Send) survives continue-as-new and still routes."""
    _reset()

    metadata = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=10),
        "retry_policy": RetryPolicy(maximum_attempts=1),
    }
    g = StateGraph(FanOutState)
    g.add_node("dispatch", dispatch, metadata=metadata)
    g.add_node("upper", upper, metadata=metadata)
    g.add_edge(START, "dispatch")
    g.add_edge("upper", END)

    task_queue = f"graph-cached-fan-out-{uuid4()}"

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[FanOutContinueAsNewWorkflow],
        plugins=[LangGraphPlugin(graphs={"cached-fan-out": g})],
    ):
        result = await client.execute_workflow(
            FanOutContinueAsNewWorkflow.run,
            FanOutContinueAsNewInput(items=["a", "b"]),
            id=f"graph-cached-fan-out-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )

    assert sorted(result["results"]) == ["A", "B"]
    assert _execution_counts == {"dispatch": 1, "upper:a": 1, "upper:b": 1}


def goto_a(state: State) -> Command:
    _execution_counts["goto_a"] = _execution_counts.get("goto_a", 0) + 1
    return Command(update={"value": state["value"] * 10}, goto="goto_b")


def goto_b(state: State) -> Command:
    _execution_counts["goto_b"] = _execution_counts.get("goto_b", 0) + 1
    return Command(update={"value": state["value"] + 1}, goto=END)


@dataclass
class CommandCacheInput:
    cache: dict[str, Any] | None = None
    phase: int = 1
    phases: int = 2


@workflow.defn
class CommandCacheWorkflow:
    """Runs a string-goto Command graph, continuing-as-new until ``phases``."""

    @workflow.run
    async def run(self, input_data: CommandCacheInput) -> dict[str, Any]:
        app = graph("cached-command", cache=input_data.cache).compile()
        state = await app.ainvoke({"value": 1})

        if input_data.phase < input_data.phases:
            workflow.continue_as_new(
                CommandCacheInput(
                    cache=cache(),
                    phase=input_data.phase + 1,
                    phases=input_data.phases,
                )
            )

        return {"state": state, "cache": cache()}


def _command_cache_worker(client: Client, task_queue: str) -> Worker:
    metadata = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=10),
        "retry_policy": RetryPolicy(maximum_attempts=1),
    }
    g = StateGraph(State)
    g.add_node("goto_a", goto_a, metadata=metadata)
    g.add_node("goto_b", goto_b, metadata=metadata)
    g.add_edge(START, "goto_a")
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[CommandCacheWorkflow],
        plugins=[LangGraphPlugin(graphs={"cached-command": g})],
    )


async def test_graph_continue_as_new_cached_command_goto(client: Client):
    """A cached string-goto Command keeps its update and routing after continue-as-new."""
    _reset()
    task_queue = f"graph-cached-command-{uuid4()}"

    async with _command_cache_worker(client, task_queue):
        result = await client.execute_workflow(
            CommandCacheWorkflow.run,
            CommandCacheInput(),
            id=f"graph-cached-command-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )

    assert result["state"] == {"value": 11}
    assert _execution_counts == {"goto_a": 1, "goto_b": 1}


async def test_graph_cached_legacy_command_dict_unchanged(client: Client):
    """A Command cached in the pre-Send format still comes back as a plain dict.

    Before Send support the cache held the live Command, which continue-as-new
    encoded as an untagged dict under the plain cache key. Such a dict can't be
    told apart from an ordinary result, so it is returned unchanged.
    """
    _reset()
    task_queue = f"graph-cached-legacy-{uuid4()}"

    async with _command_cache_worker(client, task_queue):
        first = await client.execute_workflow(
            CommandCacheWorkflow.run,
            CommandCacheInput(phases=1),
            id=f"graph-cached-legacy-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )
        legacy_cache = {
            key.removesuffix(":command"): value for key, value in first["cache"].items()
        }
        assert legacy_cache.keys() != first["cache"].keys()
        second = await client.execute_workflow(
            CommandCacheWorkflow.run,
            CommandCacheInput(cache=legacy_cache, phases=1),
            id=f"graph-cached-legacy-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )

    assert first["state"] == {"value": 11}
    # Each untagged dict is applied as a state update with no "value" key, so
    # the Command's update and routing are skipped, as they were before.
    assert second["state"] == {"value": 1}
    assert _execution_counts == {"goto_a": 1, "goto_b": 1}


# Results are cached under the plain key and Commands under "<key>:command",
# so a result dict comes back as is, even when it looks like a cache marker
# wrapping a Command payload.
_MARKER = "__temporal_langgraph_command__"
ResultState = TypedDict("ResultState", {"__temporal_langgraph_command__": Any})


def ordinary_result(state: ResultState) -> dict[str, Any]:
    _execution_counts["ordinary"] = _execution_counts.get("ordinary", 0) + 1
    return {_MARKER: state["__temporal_langgraph_command__"]}


@dataclass
class OrdinaryResultInput:
    marker: Any
    cache: dict[str, Any] | None = None
    phase: int = 1


@workflow.defn
class OrdinaryResultWorkflow:
    @workflow.run
    async def run(self, input_data: OrdinaryResultInput) -> dict[str, Any]:
        app = graph("cached-ordinary", cache=input_data.cache).compile()
        state = await app.ainvoke({_MARKER: input_data.marker})

        if input_data.phase < 2:
            workflow.continue_as_new(
                OrdinaryResultInput(marker=input_data.marker, cache=cache(), phase=2)
            )

        return {"state": state, "cache": cache()}


@pytest.mark.parametrize(
    "marker",
    [
        "ordinary",
        {"graph": None, "update": {"value": 1}, "resume": None, "goto": "elsewhere"},
    ],
)
async def test_graph_continue_as_new_cached_ordinary_dict(client: Client, marker: Any):
    """A cached result dict is never mistaken for a cached Command."""
    _reset()
    metadata = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=10),
        "retry_policy": RetryPolicy(maximum_attempts=1),
    }
    g = StateGraph(ResultState)
    g.add_node("ordinary_result", ordinary_result, metadata=metadata)
    g.add_edge(START, "ordinary_result")

    task_queue = f"graph-cached-ordinary-{uuid4()}"

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[OrdinaryResultWorkflow],
        plugins=[LangGraphPlugin(graphs={"cached-ordinary": g})],
    ):
        result = await client.execute_workflow(
            OrdinaryResultWorkflow.run,
            OrdinaryResultInput(marker=marker),
            id=f"graph-cached-ordinary-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )

    assert result["state"] == {_MARKER: marker}
    assert list(result["cache"].values()) == [{_MARKER: marker}]
    assert _execution_counts == {"ordinary": 1}


@dataclass(repr=False)
class Tags:
    names: set[str]


@Number.register
class Meters:
    """A number type whose ``str()`` shows its address."""

    def __init__(self, value: float) -> None:
        self.value = value


def test_cache_key_reads_values():
    # str() of these depends on object identity and set order, which differ
    # between processes.
    assert cache_key("task", (Tags({"a", "b"}),), {}) == cache_key(
        "task", (Tags({"b", "a"}),), {}
    )
    # A plain value with the same contents is a different argument.
    assert cache_key("task", (Tags({"a"}),), {}) != cache_key(
        "task", ({"names": ["a"]},), {}
    )
    assert cache_key("task", ({"a"},), {}) != cache_key("task", (["a"],), {})


def _new_run(cache: dict[str, Any] | None = None) -> None:
    """Start a new run on this event loop that got ``cache`` from the last one."""
    setattr(asyncio.get_running_loop(), _RUN_CACHE, _RunCache())
    set_task_cache(cache)


async def _occurrence_keys() -> None:
    key = cache_key("task", ("job-42",), {})
    other = cache_key("task", ("job-43",), {})
    _new_run()
    # The first call keeps the key earlier versions wrote, so caches they
    # carried through continue-as-new still hit; each repeat gets its own.
    assert [occurrence_key(key) for _ in range(3)] == [key, f"{key}#1", f"{key}#2"]
    assert occurrence_key(other) == other
    # Each call of a workflow-side node or task counts its own calls under
    # its own keys.
    with call_scope("node"):
        first = [occurrence_key(key) for _ in range(2)]
    with call_scope("node"):
        second = occurrence_key(key)
    assert first[0].startswith(f"{key}@") and first[1] == f"{first[0]}#1"
    assert second not in (key, first[0])
    # A run counts on when graph() or entrypoint() is called again, and the
    # next run starts counting again.
    set_task_cache({})
    assert occurrence_key(key) == f"{key}#3"
    _new_run()
    assert occurrence_key(key) == key
    # A call that failed or was interrupted stored no result, so the next
    # identical call takes its place. Places go back lowest first.
    _new_run()
    calls = [occurrence_key(key) for _ in range(3)]
    release(calls[1])
    release(calls[0])
    assert [occurrence_key(key) for _ in range(3)] == [key, f"{key}#1", f"{key}#3"]
    # A node or task call that failed gives its place back too, and the
    # places of its calls, so its retry makes them under the same keys.
    # Their results stay in the cache but are stale: the retry's call runs.
    inner: list[str] = []
    with pytest.raises(ValueError), call_scope("node"):
        inner.append(occurrence_key(key))
        cache_put(inner[0], {inner[0]: "failed attempt"})
        raise ValueError
    assert get_task_cache() == {inner[0]: "failed attempt"}
    with call_scope("node"):
        assert occurrence_key(key) == inner[0]
        assert cache_lookup(inner[0]) is None
    assert get_task_cache() == {}
    # An interrupted one keeps them: the resumed call counts on.
    with pytest.raises(GraphInterrupt), call_scope("node"):
        inner.append(occurrence_key(key))
        raise GraphInterrupt
    with call_scope("node"):
        assert occurrence_key(key) == f"{inner[1]}#1"
    # A call that the failed call's retry doesn't make, because LangGraph
    # got its result from a checkpoint, keeps the result for the next run.
    _new_run()
    kept: list[str] = []
    with pytest.raises(ValueError), call_scope("node"):
        kept.append(occurrence_key(other))
        cache_put(kept[0], {kept[0]: "finished"})
        raise ValueError
    with call_scope("node"):
        pass
    _new_run(get_task_cache())
    with call_scope("node"):
        assert occurrence_key(other) == kept[0]
    assert cache_lookup(kept[0]) == {kept[0]: "finished"}
    # When LangGraph runs a failed call again from its checkpoint, as the
    # same task, the calls made in it keep their places: one it restores
    # from the checkpoint is not made again, and the one that failed takes
    # the place it gave back.
    _new_run()
    token = var_child_runnable_config.set(
        RunnableConfig(metadata={"langgraph_checkpoint_ns": "node:1"})
    )
    done: list[str] = []
    with pytest.raises(ValueError), call_scope("node"):
        done.append(occurrence_key(key))
        cache_put(done[0], {done[0]: "finished"})
        release(occurrence_key(key))
        raise ValueError
    with call_scope("node"):
        assert occurrence_key(key) == f"{done[0]}#1"
    var_child_runnable_config.reset(token)
    _new_run(get_task_cache())
    assert cache_lookup(done[0]) == {done[0]: "finished"}
    # Calls with other input count apart, so a failed call never shares a
    # scope with a call that has other input.
    _new_run()
    with call_scope("node", ("a",)):
        first = [occurrence_key(key)]
    with call_scope("node", ("b",)):
        assert occurrence_key(key) != first[0]
    # A scope's place is not a place of an Activity call with the same name
    # and input.
    _new_run()
    with call_scope("task", ("job-42",)):
        pass
    assert occurrence_key(key) == key
    # A carried result is served once, even when an entrypoint invoked again
    # after a failure is given the same cache again: its retried call runs.
    _new_run({key: "carried"})
    with pytest.raises(ValueError), invocation_scope("entry"):
        assert cache_lookup(occurrence_key(key)) == {key: "carried"}
        raise ValueError
    with pytest.raises(ValueError), invocation_scope("entry"):
        retry = occurrence_key(key)
        assert cache_lookup(retry) is None
        release(retry)
        raise ValueError
    set_task_cache({key: "carried"})
    assert cache_lookup(occurrence_key(key)) is None


def test_repeated_calls_get_their_own_keys():
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_occurrence_keys())
    finally:
        loop.close()


@contextmanager
def _in_task(namespace: str) -> Generator[None, None, None]:
    """Run the block as the LangGraph task with checkpoint namespace ``namespace``."""
    token = var_child_runnable_config.set(
        RunnableConfig(metadata={"langgraph_checkpoint_ns": namespace})
    )
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


async def _keys_after_retry_in_failed_invocation() -> list[str]:
    key = cache_key("task", ("job-42",), {})
    _new_run()
    with pytest.raises(ValueError), invocation_scope("entry"):
        with pytest.raises(ValueError), _in_task("task:1"), call_scope("task"):
            occurrence_key(key)
            occurrence_key(key)
            raise ValueError
        with _in_task("task:2"), call_scope("task"):
            occurrence_key(key)
        raise ValueError
    with invocation_scope("entry"), call_scope("task"):
        return [occurrence_key(key) for _ in range(2)]


def test_retried_task_gives_its_places_back_once():
    """An invocation that fails after retrying a task gives each place back once.

    The retry makes the failed attempt's calls under the same keys. Given
    back twice, a place would go to both identical calls of the next
    invocation, and one result would replace the other.
    """
    first, second = asyncio.run(_keys_after_retry_in_failed_invocation())
    assert first != second


def test_failed_summary_gives_its_place_back(monkeypatch: pytest.MonkeyPatch):
    """A summary_fn that raises gives the call's place back, as a failed Activity does.

    The retry then caches its result under the call's own key, where the
    next run's first identical call looks for it.
    """
    summaries: list[str | None] = [None, "job"]

    def summary_fn(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:  # pyright: ignore[reportUnusedParameter]
        summary = summaries.pop(0)
        if summary is None:
            raise ValueError("no summary")
        return summary

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        return ActivityOutput(result="done")

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    call = wrap_execute_activity(execute_activity, "task", summary_fn)

    async def run() -> dict[str, Any]:
        _new_run()
        with pytest.raises(ValueError):
            await call("job-42")
        assert await call("job-42") == "done"
        return get_task_cache()

    assert asyncio.run(run()) == {cache_key("task", ("job-42",), {}): "done"}


def _subgraph_after_resume(
    monkeypatch: pytest.MonkeyPatch,
    checkpointer: bool | None,
    caller: str,
    stop: str,
) -> tuple[Any, Any, int]:
    """Run a subgraph in a node or entrypoint that then stops once, and resume it.

    The caller runs ``graph("child")`` compiled with ``checkpointer`` and
    then fails or is interrupted once, and LangGraph resumes it from its
    checkpoint as the same task. A new run then gets the cache and makes the
    same calls. Return the resumed result, the new run's result and the
    number of Activities the new run executed.
    """
    executed: list[dict[str, int]] = []

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        executed.append({"value": len(executed) + 1})
        return ActivityOutput(result=executed[-1])

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    fetch = wrap_execute_activity(execute_activity, "graph-node:child.fetch")

    async def fetch_node(state: State) -> dict[str, int]:
        return await fetch(state)

    child = StateGraph(State)
    child.add_node("fetch", fetch_node)
    child.add_edge(START, "fetch")
    monkeypatch.setitem(_workflow_graphs, "run", {"child": child})
    failures = [ValueError("failed after the subgraph")] if stop == "fail" else []
    pauses = [stop == "interrupt"]

    async def run_child(state: State) -> dict[str, int]:
        result = await graph("child").compile(checkpointer=checkpointer).ainvoke(state)
        if failures:
            raise failures.pop()
        if pauses[0]:
            interrupt("continue?")
        return result

    if caller == "node":
        parent = StateGraph(State)
        parent.add_node("run_child", wrap_workflow("parent.run_child", run_child))
        parent.add_edge(START, "run_child")
        app: Any = parent.compile(checkpointer=InMemorySaver())
    else:
        app = lg_entrypoint(checkpointer=InMemorySaver())(run_child)
        for node in app.nodes.values():
            track_invocations(node.bound)

    async def run() -> tuple[Any, Any, int]:
        _new_run()
        config = RunnableConfig(configurable={"thread_id": "1"})
        if failures:
            with pytest.raises(ValueError):
                await app.ainvoke({"value": 0}, config)
            resumed = await app.ainvoke(None, config)
        else:
            await app.ainvoke({"value": 0}, config)
            resumed = await app.ainvoke(Command(resume="yes"), config)
        pauses[0] = False
        _new_run(get_task_cache())
        before = len(executed)
        config = RunnableConfig(configurable={"thread_id": "2"})
        return resumed, await app.ainvoke({"value": 0}, config), len(executed) - before

    return asyncio.run(run())


@pytest.mark.parametrize("stop", ["fail", "interrupt"])
@pytest.mark.parametrize("caller", ["node", "entrypoint"])
def test_rerun_subgraph_gives_its_places_back(
    monkeypatch: pytest.MonkeyPatch, caller: str, stop: str
):
    """A subgraph compiled with checkpointer=False makes its calls again under their keys.

    LangGraph runs it again when it resumes the node or entrypoint that ran
    it. Its call replaces the result of the first attempt, so after
    continue-as-new the call gets the result the resumed run returned and
    no Activity runs.
    """
    resumed, again, ran = _subgraph_after_resume(monkeypatch, False, caller, stop)
    assert resumed == {"value": 2}
    assert again == resumed
    assert ran == 0


@pytest.mark.parametrize("stop", ["fail", "interrupt"])
@pytest.mark.parametrize("caller", ["node", "entrypoint"])
def test_restored_subgraph_keeps_its_places(
    monkeypatch: pytest.MonkeyPatch, caller: str, stop: str
):
    """A subgraph that inherits the checkpointer keeps its calls' places.

    LangGraph restores it when it resumes the node or entrypoint that ran
    it, so it makes no call again, and after continue-as-new the call gets
    the first attempt's result and no Activity runs.
    """
    resumed, again, ran = _subgraph_after_resume(monkeypatch, None, caller, stop)
    assert resumed == {"value": 1}
    assert again == resumed
    assert ran == 0


def test_parallel_graph_runs_keep_their_results(monkeypatch: pytest.MonkeyPatch):
    """Parallel runs of one graph get their own results back after continue-as-new.

    An entrypoint runs a graph for two inputs at once, and both runs reach a
    workflow-side node with the same input, the second input's run first.
    After continue-as-new the Activities before that node come from the
    cache, so the first input's run reaches it first. Each run still gets
    its own result, and no Activity runs.
    """
    executed: list[Any] = []

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        executed.append(args[1].args)
        index = len(executed)
        if args[1].args == (1,):
            await asyncio.sleep(0.01)
        return ActivityOutput(result=index)

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    prepare = wrap_execute_activity(execute_activity, "graph-node:runs.prepare")
    fetch = wrap_execute_activity(execute_activity, "task:fetch")

    async def prepare_node(state: State) -> dict[str, int]:
        await prepare(state["value"])
        return {"value": 0}

    async def fetch_node(state: State) -> dict[str, int]:  # pyright: ignore[reportUnusedParameter]
        return {"value": await fetch("job-42")}

    runs = StateGraph(State)
    runs.add_node("prepare", prepare_node)
    runs.add_node("fetch", wrap_workflow("runs.fetch", fetch_node))
    runs.add_edge(START, "prepare")
    runs.add_edge("prepare", "fetch")
    monkeypatch.setitem(_workflow_graphs, "run", {"runs": runs})

    async def run_both(inputs: list[int]) -> list[int]:
        app = graph("runs").compile()
        results = await asyncio.gather(*(app.ainvoke({"value": x}) for x in inputs))
        return [result["value"] for result in results]

    both: Any = lg_entrypoint()(run_both)
    for node in both.nodes.values():
        track_invocations(node.bound)

    async def run() -> tuple[list[int], list[int], int]:
        _new_run()
        first = await both.ainvoke([1, 2])
        _new_run(get_task_cache())
        before = len(executed)
        return first, await both.ainvoke([1, 2]), len(executed) - before

    first, again, ran = asyncio.run(run())
    assert first == [4, 3]
    assert again == first
    assert ran == 0


def test_parallel_runs_with_other_input_keep_their_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    """Parallel runs of one graph with other input keep their calls when they start in another order.

    An entrypoint runs a graph for two inputs, each after its own Activity,
    and the second input's Activity finishes first. After continue-as-new
    both come from the cache, so the first input's run starts first. Each
    run still finds its calls by its input, and no Activity runs.
    """
    executed: list[Any] = []

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        executed.append(args[1].args)
        if args[1].args == ("pre-1",):
            await asyncio.sleep(0.02)
        return ActivityOutput(result=len(executed))

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    pre = wrap_execute_activity(execute_activity, "task:pre")
    child = wrap_execute_activity(execute_activity, "task:child")

    async def work(state: State) -> dict[str, int]:
        return {"value": await child(f"child-{state['value']}")}

    sub = StateGraph(State)
    sub.add_node("work", wrap_workflow("sub.work", work))
    sub.add_edge(START, "work")
    monkeypatch.setitem(_workflow_graphs, "run", {"sub": sub})

    async def branch(x: int) -> int:
        await pre(f"pre-{x}")
        return (await graph("sub").compile().ainvoke({"value": x}))["value"]

    async def run_both(inputs: list[int]) -> list[int]:
        return list(await asyncio.gather(*(branch(x) for x in inputs)))

    both: Any = lg_entrypoint()(run_both)
    for node in both.nodes.values():
        track_invocations(node.bound)

    async def run() -> tuple[list[int], list[int], int]:
        _new_run()
        first = await both.ainvoke([1, 2])
        _new_run(get_task_cache())
        before = len(executed)
        return first, await both.ainvoke([1, 2]), len(executed) - before

    first, again, ran = asyncio.run(run())
    assert first == [4, 3]
    assert again == first
    assert ran == 0


async def _wrapped_scope(injected: frozenset[str], **kwargs: Any) -> str:
    """Return the key of a call made in a workflow-side function given ``kwargs``."""
    keys: list[str] = []

    async def body(*args: Any, **kwargs: Any) -> None:  # pyright: ignore[reportUnusedParameter]
        keys.append(occurrence_key("key"))

    set_task_cache({})
    await wrap_workflow("node", body, injected=injected)("a", **kwargs)
    return keys[0]


def test_injected_keywords_are_not_input():
    """The config LangGraph passes a node is not input; a config given to a task is."""
    node = frozenset({"config", "runtime"})
    assert asyncio.run(_wrapped_scope(node, config={"run_id": 1})) == asyncio.run(
        _wrapped_scope(node, config={"run_id": 2}, runtime=object())
    )
    assert asyncio.run(_wrapped_scope(frozenset(), config="bad")) != asyncio.run(
        _wrapped_scope(frozenset(), config="good")
    )


def _scope(*args: Any) -> str:
    """Return the key of a call made in a ``call_scope()`` with ``args``, in a new run."""

    async def call() -> str:
        set_task_cache({})
        with call_scope("node", args):
            return occurrence_key("key")

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(call())
    finally:
        loop.close()


def _scopes_read_values() -> None:
    # str() of these shows an address or an order, so a scope reads their
    # values or, for an object without one, its class. Both helpers stay
    # alive, so their addresses differ, as on two Workers.
    helpers = [object(), object()]
    assert _scope(helpers[0], {"a", "b"}) == _scope(helpers[1], {"b", "a"})
    meters = [Meters(1), Meters(1)]
    assert _scope(meters[0]) == _scope(meters[1])
    assert _scope(Decimal("1.5")) != _scope(Decimal("2.5"))
    assert _scope({(1, 2): Tags({"a", "b"}), "n": 1}) == _scope(
        {"n": 1, (1, 2): Tags({"b", "a"})}
    )
    # LangChain Core 1.9 generates a random ID when none is provided.
    message_scope = _scope(HumanMessage("hi", id="message"))
    assert message_scope == _scope(HumanMessage("hi", id="message"))
    assert message_scope != _scope(HumanMessage("bye", id="message"))
    assert message_scope != _scope(HumanMessage("hi", id="another-message"))
    assert _scope(Tags({"a"})) != _scope(Tags({"b"}))
    assert _scope(Tags({"a"})) != _scope({"names": ["a"]})
    assert _scope("a") != _scope("b")


def test_scopes_read_values():
    copy_context().run(_scopes_read_values)


_SCOPE_IN_NEW_PROCESS = """
import asyncio
import json
from temporalio.langgraph._task_cache import call_scope, occurrence_key, set_task_cache

async def scope():
    set_task_cache({})
    state = {"tags": {"a", "b", "c"}, frozenset({"x", "y"}): json.dumps, "client": object()}
    with call_scope("node", (state,)):
        return occurrence_key("key")

print(asyncio.run(scope()))
"""


def test_scopes_match_across_processes():
    """A scope is the same on every Worker, though str() of its input is not.

    Each process has its own hash seed, so its own set order, and its own
    object addresses.
    """
    keys = {
        subprocess.run(
            [sys.executable, "-c", _SCOPE_IN_NEW_PROCESS],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1", "2")
    }
    assert len(keys) == 1


class FactoryState(TypedDict):
    value: int
    low: int
    high: int


def make_scaled(field: str, factor: int):
    """Return a closure node setting ``field`` to ``value * factor``.

    Every closure built here shares the qualname
    ``make_scaled.<locals>.scale``, so their cache entries must be keyed
    by their distinct ``<graph>.<node>`` activity names, not the qualname.
    """

    async def scale(state: FactoryState) -> dict[str, int]:
        _execution_counts[field] = _execution_counts.get(field, 0) + 1
        return {field: state["value"] * factor}

    return scale


@dataclass
class FactoryCacheInput:
    value: int
    cache: dict[str, Any] | None = None
    phase: int = 1


@workflow.defn
class FactoryCacheWorkflow:
    """Runs two same-qualname closure nodes in parallel, continuing-as-new once.

    The parallel nodes receive identical state, so one cache entry shared
    between them would make the second node return the first's result.
    """

    @workflow.run
    async def run(self, input_data: FactoryCacheInput) -> dict[str, int]:
        app = graph("cached-factory", cache=input_data.cache).compile()
        result = await app.ainvoke({"value": input_data.value, "low": 0, "high": 0})

        if input_data.phase < 2:
            workflow.continue_as_new(
                FactoryCacheInput(value=input_data.value, cache=cache(), phase=2)
            )

        return result


async def test_graph_continue_as_new_cached_factory_nodes(client: Client):
    """Same-qualname closures cache under distinct ids and stay distinct.

    Both factory closures run with identical args, so an implementation
    keying them by their shared qualname would reuse one entry: one node
    would return the other's result and only one would execute. Each must
    run once, and phase 2 must hit each node's own entry.
    """
    _reset()
    metadata = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=10),
    }
    g = StateGraph(FactoryState)
    g.add_node("low", make_scaled("low", 2), metadata=metadata)
    g.add_node("high", make_scaled("high", 10), metadata=metadata)
    g.add_edge(START, "low")
    g.add_edge(START, "high")

    task_queue = f"graph-cached-factory-{uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[FactoryCacheWorkflow],
        plugins=[LangGraphPlugin(graphs={"cached-factory": g})],
    ):
        result = await client.execute_workflow(
            FactoryCacheWorkflow.run,
            FactoryCacheInput(value=5),
            id=f"graph-cached-factory-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )

    assert result == {"value": 5, "low": 10, "high": 50}
    assert _execution_counts == {"low": 1, "high": 1}


@dataclass
class NodeKeyInput:
    value: int
    cache: dict[str, Any] | None = None
    phase: int = 1


@workflow.defn
class NodeKeyWorkflow:
    """Runs the one-node graph, continuing-as-new once with the cache."""

    @workflow.run
    async def run(self, input_data: NodeKeyInput) -> dict[str, Any]:
        app = graph("cached-node-id", cache=input_data.cache).compile()
        state = await app.ainvoke({"value": input_data.value})

        if input_data.phase < 2:
            workflow.continue_as_new(
                NodeKeyInput(value=input_data.value, cache=cache(), phase=2)
            )

        return {"state": state, "cache": cache()}


async def test_graph_continue_as_new_cached_node_key(client: Client):
    """A Graph API node's cache entries are keyed by its activity name.

    The seeded key is written out, so a change to the node's id, to the
    arguments that go into the key or to the hash fails here: a run that
    carries a cache through continue-as-new needs the same keys to replay.
    The function's ``module.qualname``, which keyed a module-level node's
    entries before, is not read any more. The seeded results (41 and 13)
    differ from a real execution (20 * 2) so a cache miss is observable.
    """
    _reset()
    metadata = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=10),
    }
    g = StateGraph(State)
    g.add_node("double", double, metadata=metadata)
    g.add_edge(START, "double")

    initial = {"value": 20}
    key = "ec9773a01c5b8f9ceaf0ee9d1d1f93ed"
    assert key == cache_key("graph-node:cached-node-id.double", (initial,), {}, None)
    qualname_id = f"{double.__module__}.{double.__qualname__}"
    seeded = {
        key: {"value": 41},
        cache_key(qualname_id, (initial,), {}, None): {"value": 13},
    }

    task_queue = f"graph-cached-node-id-{uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[NodeKeyWorkflow],
        plugins=[LangGraphPlugin(graphs={"cached-node-id": g})],
    ):
        result = await client.execute_workflow(
            NodeKeyWorkflow.run,
            NodeKeyInput(value=20, cache=seeded),
            id=f"graph-cached-node-id-{uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )

    assert result["state"] == {"value": 41}
    assert result["cache"] == seeded
    assert _execution_counts == {}


async def _route_sends(jobs: list[str]) -> list[str]:
    """Run a router in one ``Send`` task per job of one node, in packet order.

    Return the key of the call each task's router made.
    """
    keys: list[str] = []

    async def route(state: dict[str, Any]) -> str:
        keys.append(occurrence_key(cache_key("task", (state["job_id"],), {})))
        return END

    router = scope_router("graph.node.route", RunnableCallable(None, route))
    set_task_cache({})
    for index, job in enumerate(jobs):
        config = RunnableConfig(metadata={"langgraph_path": ("__pregel_push", index)})
        await router.ainvoke({"job_id": job}, config)
    return keys


def test_router_calls_keep_their_keys_when_sends_reorder():
    """The routers of ``Send`` tasks with other input keep their keys in any packet order.

    A router can emit its packets in the order earlier calls finish, which
    changes after continue-as-new, when those calls' results come from the
    cache. Routers with the same input still take a key each.
    """
    first = asyncio.run(_route_sends(["job-42", "job-43"]))
    assert asyncio.run(_route_sends(["job-43", "job-42"])) == first[::-1]
    same = asyncio.run(_route_sends(["job-42", "job-42"]))
    assert same[0] != same[1]


def test_sends_in_another_order_keep_their_routers_results(
    monkeypatch: pytest.MonkeyPatch,
):
    """A ``Send`` task's router gets its cached result when the packets come in another order.

    The router at START emits a packet per check, in the order the checks
    finish. After continue-as-new they come from the cache and finish in
    the other order, and no Activity runs.
    """
    executed: list[Any] = []

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        executed.append(args[1].args)
        if args[1].args == ("pre", 1):
            await asyncio.sleep(0.02)
        return ActivityOutput(result=len(executed))

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    check = wrap_execute_activity(execute_activity, "task:check")

    async def fan_out(state: Fan) -> list[Send]:  # pyright: ignore[reportUnusedParameter]
        done: list[int] = []

        async def one(x: int) -> None:
            await check("pre", x)
            done.append(x)

        await asyncio.gather(one(1), one(2))
        return [Send("leaf", {"items": [x]}) for x in done]

    async def leaf(state: Fan) -> dict[str, list[int]]:
        return {"items": state["items"]}

    async def route_leaf(state: Fan) -> str:
        await check("leaf", state["items"][-1])
        return END

    builder = StateGraph(Fan)
    builder.add_node("leaf", leaf, metadata={"execute_in": "workflow"})
    builder.add_conditional_edges(START, fan_out, ["leaf"])
    builder.add_conditional_edges("leaf", route_leaf, [END])
    LangGraphPlugin(graphs={"fan": builder})

    async def run() -> list[Any]:
        _new_run()
        await builder.compile().ainvoke({"items": []})
        _new_run(get_task_cache())
        before = len(executed)
        await builder.compile().ainvoke({"items": []})
        return executed[before:]

    assert asyncio.run(run()) == []


@pytest.mark.parametrize("first", ["alias", "routed"])
def test_router_keys_follow_the_name_a_graph_runs_under(
    monkeypatch: pytest.MonkeyPatch, first: str
):
    """A graph registered under two names keys its router by the name it runs under.

    A Worker or Replayer that registered the graph only under that name
    then finds the router's cached result after continue-as-new, in
    whichever order the names were registered, and no Activity runs.
    """
    executed: list[Any] = []

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        executed.append(args)
        return ActivityOutput(result="done")

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    check = wrap_execute_activity(execute_activity, "task:check")

    async def route(state: State) -> str:
        await check(state["value"])
        return END

    def routed() -> StateGraph[Any, Any, Any, Any]:
        builder = StateGraph(State)
        builder.add_conditional_edges(START, route, [END])
        return builder

    shared, alone = routed(), routed()
    names = ["alias", "routed"] if first == "alias" else ["routed", "alias"]
    LangGraphPlugin(graphs={name: shared for name in names})
    LangGraphPlugin(graphs={"routed": alone})

    async def run() -> int:
        monkeypatch.setitem(
            _workflow_graphs, "run", {"alias": shared, "routed": shared}
        )
        _new_run()
        await graph("routed").compile().ainvoke({"value": 1})
        monkeypatch.setitem(_workflow_graphs, "run", {"routed": alone})
        _new_run(get_task_cache())
        before = len(executed)
        await graph("routed").compile().ainvoke({"value": 1})
        return len(executed) - before

    assert asyncio.run(run()) == 0


def test_router_registered_twice_keeps_its_keys(monkeypatch: pytest.MonkeyPatch):
    """A graph that two plugins are built with has its router wrapped once.

    Its calls then take the same keys as on a Worker or Replayer that
    registered the graph once, so after continue-as-new the router's call
    gets its cached result and no Activity runs.
    """
    executed: list[Any] = []

    async def execute_activity(*args: Any, **kwargs: Any) -> ActivityOutput:  # pyright: ignore[reportUnusedParameter]
        executed.append(args)
        return ActivityOutput(result="done")

    monkeypatch.setattr(workflow, "info", lambda: SimpleNamespace(run_id="run"))
    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    check = wrap_execute_activity(execute_activity, "task:check")

    async def route(state: State) -> str:
        await check(state["value"])
        return END

    def routed() -> StateGraph[Any, Any, Any, Any]:
        builder = StateGraph(State)
        builder.add_conditional_edges(START, route, [END])
        return builder

    once, twice = routed(), routed()
    LangGraphPlugin(graphs={"routed": once})
    LangGraphPlugin(graphs={"routed": twice})
    LangGraphPlugin(graphs={"routed": twice})

    async def run() -> int:
        _new_run()
        await once.compile().ainvoke({"value": 1})
        _new_run(get_task_cache())
        before = len(executed)
        await twice.compile().ainvoke({"value": 1})
        return len(executed) - before

    assert asyncio.run(run()) == 0
