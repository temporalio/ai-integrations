"""Task result cache for continue-as-new support.

Caches task results by (task id, args, kwargs, context) hash and by how many
identical calls the same caller made before in the run, so that previously
completed calls are not re-executed after a continue-as-new when the run makes
them again in the same order. The cache state is a plain dict that can travel
through workflow.continue_as_new(). Each Workflow run has its own cache, and
only what an earlier run handed over is served, each entry once, so a call
repeated in one run executes again.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections import Counter, deque
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, time, timedelta
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from heapq import heapify, heappop, heappush
from json import dumps
from pathlib import PurePath
from typing import Any
from uuid import UUID

from langchain_core.runnables.config import var_child_runnable_config
from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel

from temporalio import workflow

# The attribute of a Workflow's event loop that holds its run's cache. The loop
# is the Workflow instance, so __init__, run and the handlers of one run share
# a cache, no other Workflow and no Replayer's instance of the same run sees
# it, and it is freed with the instance.
_RUN_CACHE = "_temporal_langgraph_task_cache"
# The configurable key that marks the runs of a graph compiled with
# checkpointer=False (see track_reruns() in _workflow.py).
NO_CHECKPOINTER = "__temporal_langgraph_no_checkpointer"


class _RunCache:
    """The task cache of one Workflow run.

    Both dicts map a call's key to its entries in the cache dict: its result
    or Command, and its value types. ``carried`` holds what an earlier run
    handed over and this run has not served yet. ``results`` holds the served
    entries and this run's own results.
    """

    def __init__(self) -> None:
        self.carried: dict[str, dict[str, Any]] = {}
        self.results: dict[str, dict[str, Any]] = {}
        # Per key, how many places calls in this run have taken, and the
        # places given back by calls that stored no result. Neither is part
        # of the cache, so they do not travel through continue-as-new.
        self.uses: dict[str, int] = {}
        self.free: dict[str, list[int]] = {}
        # The keys of results written in this run by calls made in a node or
        # task call that then failed (see call_scope()). Not part of the
        # cache either.
        self.stale: set[str] = set()
        # The keys whose places calls in a graph compiled with
        # checkpointer=False took last (see occurrence_key()). Not part of
        # the cache either.
        self.rerun: set[str] = set()
        # Per scope whose last call failed or was interrupted: the LangGraph
        # task that call ran as, the keys the calls made in it took that a
        # checkpoint can restore, those of earlier attempts resumed from the
        # checkpoint included, and whether it failed (see call_scope()). Not
        # part of the cache either.
        self.failed: dict[str, tuple[str | None, list[str], bool]] = {}
        # Per LangGraph task of an entrypoint invocation that failed, was
        # cancelled or was interrupted: its place in the enclosing scope if it
        # is nested, and the places its finished calls held that a checkpoint
        # can restore, which it gave back unless it was interrupted (see
        # invocation_scope()). Not part of the cache either.
        self.failed_invocations: dict[str, tuple[str | None, list[str]]] = {}


def _run_cache() -> _RunCache:
    loop = asyncio.get_running_loop()
    run: _RunCache | None = getattr(loop, _RUN_CACHE, None)
    if run is None:
        run = _RunCache()
        setattr(loop, _RUN_CACHE, run)
    return run


def _counting_run() -> _RunCache | None:
    """Return the run's cache in a Workflow, or one that set_task_cache() made.

    Calls made elsewhere, such as in a registered graph run by an Activity,
    are not counted.
    """
    if workflow.in_workflow():
        return _run_cache()
    try:
        return getattr(asyncio.get_running_loop(), _RUN_CACHE, None)
    except RuntimeError:
        return None


# The call of a workflow-side node or task that the current code runs in (see
# call_scope()), or "" outside one.
_scope: ContextVar[str] = ContextVar("_temporal_task_scope", default="")
# The checkpoint namespace of the LangGraph task that call runs in, or "".
_scope_task: ContextVar[str] = ContextVar("_temporal_task_scope_task", default="")
# The keys that the calls made in that call took, its nested calls' included.
_taken: ContextVar[list[str] | None] = ContextVar("_temporal_task_taken", default=None)
# The task namespace that the current graph run was invoked from, with the key
# of that invocation (see graph_run()), or None outside such a run.
_run_key: ContextVar[tuple[str, str] | None] = ContextVar(
    "_temporal_task_run_key", default=None
)
# How many runs of each graph with each input the current call or invocation
# has started (see graph_run()), or None outside one.
_runs: ContextVar[dict[str, int] | None] = ContextVar(
    "_temporal_task_runs", default=None
)
# The keys whose places the calls of the current entrypoint invocation gave
# back (see invocation_scope()), or None outside one.
_returned: ContextVar[list[str] | None] = ContextVar(
    "_temporal_task_returned", default=None
)


def set_task_cache(cache: dict[str, Any] | None) -> None:
    """Add a cache from an earlier run to the current run's task cache.

    Entries of a call the run already holds are skipped, so a cache passed
    again is not served twice and never replaces a newer result.
    """
    run = _run_cache()
    calls: dict[str, dict[str, Any]] = {}
    for name, value in (cache or {}).items():
        # A call's entries are named "<key>", "<key>:command" and "<key>:types".
        calls.setdefault(name.partition(":")[0], {})[name] = value
    for key, entries in calls.items():
        if key not in run.results:
            run.carried.setdefault(key, entries)


def get_task_cache() -> dict[str, Any]:
    """Get the current run's task cache as one dict for the next run."""
    run = _run_cache()
    return {
        name: value
        for entries in (*run.carried.values(), *run.results.values())
        for name, value in entries.items()
    }


def occurrence_key(key: str, per_run: bool = True) -> str:
    """Return the cache key for this occurrence of a call in the current run.

    Calls are counted per scope (see :func:`call_scope`). The first call with
    ``key`` from the entrypoint or a top-level node keeps it, so caches
    written by earlier versions still match; calls made in a workflow-side
    node or task, or in an entrypoint invoked inside one or inside another
    entrypoint, get ``"<key>@<scope>"``. The n-th repeat adds ``"#<n>"``, so
    it does not find an earlier call's result and runs again, while the same
    calls made in the same order after continue-as-new find theirs. A call
    takes the first place that a failed or interrupted call gave back (see
    :func:`release`). A call made in a graph compiled with
    ``checkpointer=False`` is noted, since LangGraph makes it again when it
    resumes the node, task or entrypoint that ran the graph (see
    :func:`call_scope`). A call made in a subgraph run that its node, task
    or entrypoint started after another also counts per run (see
    :func:`_subgraph_runs`), unless ``per_run`` is false.
    """
    scope = _scope.get()
    runs = _subgraph_runs() if per_run else ""
    if runs:
        scope = f"{scope}/{runs}"
    base = f"{key}@{scope}" if scope else key
    run = _counting_run()
    if run is None:
        return base
    uses, free = run.uses, run.free
    if free.get(base):
        n = heappop(free[base])
    else:
        n = uses.get(base, 0)
        uses[base] = n + 1
    key = base if n == 0 else f"{base}#{n}"
    config = var_child_runnable_config.get() or {}
    if (config.get("configurable") or {}).get(NO_CHECKPOINTER):
        run.rerun.add(key)
    else:
        run.rerun.discard(key)
    taken = _taken.get()
    if taken is not None:
        taken.append(key)
    return key


def release(key: str) -> None:
    """Give back the place of the call under ``key``: it stored no result.

    The call failed or was interrupted, so the next identical call in its
    scope, such as a retry or the resumed call, takes its place, and after
    continue-as-new the first call gets that call's result.
    """
    run = _counting_run()
    if run is not None:
        base, sep, n = key.rpartition("#")
        heappush(run.free.setdefault(base if sep else key, []), int(n) if sep else 0)
        returned = _returned.get()
        if returned is not None:
            returned.append(key)


def _abandoned(err: BaseException) -> bool:
    """Return whether ``err`` ends a call for good.

    A failure or a cancellation does; an interrupt (``GraphBubbleUp``) does
    not, since LangGraph resumes the call.
    """
    return isinstance(err, (Exception, asyncio.CancelledError)) and not isinstance(
        err, GraphBubbleUp
    )


@contextmanager
def invocation_scope(
    name: str, args: tuple[Any, ...] = ()
) -> Generator[None, None, None]:
    """Track the calls made by one invocation of the entrypoint ``name``.

    Calls made directly by an entrypoint keep their keys (see
    :func:`occurrence_key`). Without this, a Workflow that invokes the
    entrypoint again after a failed or cancelled invocation would make the
    calls that had succeeded under their next places, while their earlier
    results kept the first ones for the next run to find. So if the
    invocation fails or is cancelled, the results of its calls become stale
    and the places they still hold are given back: invoked again, it makes
    them under the same keys, runs them again and replaces their results.

    When LangGraph resumes the invocation from its checkpoint instead, as the
    same task, after a failure or an interrupt, the calls it restores are not
    made again, so they keep or take back their places and their results for
    the next run, and the call that failed takes the place it gave back. If
    the resumed attempt fails, the restored calls still count as the
    invocation's own. Calls made in a graph compiled with
    ``checkpointer=False`` are not restored, since LangGraph runs that graph
    again: they give their places back when the invocation fails or is
    interrupted, so the graph makes them again under the same keys.

    An entrypoint invoked inside another invocation, or inside a
    workflow-side node or task, is tracked the same way, so a failure the
    enclosing code catches is cleaned up too; its calls also count as the
    enclosing call's. It counts them per invocation with its input ``args``,
    as a workflow-side task does (see :func:`call_scope`), so parallel
    invocations keep their own results. Resumed from its checkpoint, it keeps
    the place it had, since the input LangGraph restores can differ, such as
    a list for a tuple.
    """
    task = _langgraph_task()
    run = _counting_run()
    failed = run.failed_invocations if run is not None else None
    earlier_key: str | None = None
    restored: list[str] = []
    if failed is not None and task is not None and task in failed:
        earlier_key, restored = failed.pop(task)
    outer_taken, outer_returned = _taken.get(), _returned.get()
    key: str | None = None
    scope = _scope.get()
    if outer_taken is not None:
        if earlier_key is not None:
            key = earlier_key
            _reclaim([key])
        else:
            key = occurrence_key(_scope_key(name, args, {}), per_run=False)
        scope = sha256(key.encode()).hexdigest()[:16]
    scope_token = _scope.set(scope)
    task_token = _scope_task.set(task or "")
    runs_token = _runs.set({})
    _reclaim(restored)
    taken: list[str] = list(restored)
    returned: list[str] = []
    taken_token = _taken.set(taken)
    returned_token = _returned.set(returned)
    try:
        yield
    except BaseException as err:
        # A place given back may have been taken again since, by this
        # invocation or another, so only the places still held count.
        held = list((Counter(taken) - Counter(returned)).elements())
        rerun = set(_reruns(held))
        if _abandoned(err):
            _retire(taken)
        for taken_key in held:
            if _abandoned(err) or taken_key in rerun:
                release(taken_key)
        if failed is not None and task is not None:
            failed[task] = (key, [k for k in held if k not in rerun])
        if key is not None:
            release(key)
        raise
    finally:
        _returned.reset(returned_token)
        _taken.reset(taken_token)
        _runs.reset(runs_token)
        _scope_task.reset(task_token)
        _scope.reset(scope_token)
        if outer_taken is not None:
            # The enclosing call has the restored keys from the earlier attempt.
            outer_taken.extend(taken[len(restored) :])
        if outer_returned is not None:
            outer_returned.extend(returned)


@contextmanager
def call_scope(
    name: str,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> Generator[None, None, None]:
    """Count the calls made in this block per call of the workflow-side ``name``.

    The scope is a hash of the enclosing scope, ``name`` with the caller's
    ``args`` and ``kwargs`` (see :func:`_stable`), and its place among the
    enclosing scope's identical calls, taken before the call awaits
    anything. So it is the same in every run and on every Worker that makes
    the same calls in the same order, whatever order parallel calls finish
    in, and calls with other input never share one. If the block raises,
    its place is given back, as a failed call's is.

    If it fails or is cancelled, rather than interrupted, the results of the
    calls made in it become stale. When LangGraph runs it again from its
    checkpoint, as the same task, after a failure or an interrupt, those
    calls keep their places: one LangGraph restores from the checkpoint is
    not made again and keeps its result for the next run, and the one that
    failed takes the place it gave back. If the resumed attempt fails, the
    restored calls still count as the call's own. Calls made in a graph
    compiled with ``checkpointer=False`` are not restored, since LangGraph
    runs that graph again from its start: when the block fails or is
    interrupted, they give back the places they still hold, so the graph
    makes them again under the same keys. When a failed call is called
    again as another task, such as by a retry, its calls count from the
    first place again, so they are made under the same keys, run again and
    replace their results.
    """
    key = occurrence_key(_scope_key(name, args, kwargs or {}))
    scope = sha256(key.encode()).hexdigest()[:16]
    task = _langgraph_task()
    run = _counting_run()
    failed = run.failed if run is not None else None
    restored: list[str] = []
    if failed is not None and scope in failed:
        failed_task, failed_keys, abandoned = failed.pop(scope)
        if task is not None and task == failed_task:
            restored = failed_keys
        elif abandoned:
            _restart(failed_keys)
    taken: list[str] = list(restored)
    token = _scope.set(scope)
    task_token = _scope_task.set(task or "")
    runs_token = _runs.set({})
    taken_token = _taken.set(taken)
    try:
        yield
    except BaseException as err:
        if _abandoned(err):
            _retire(taken)
        rerun = _reruns(taken)
        _give_back(rerun)
        if failed is not None:
            made_again = set(rerun)
            restorable = [k for k in taken if k not in made_again]
            failed[scope] = (task, restorable, _abandoned(err))
        release(key)
        raise
    finally:
        _taken.reset(taken_token)
        _runs.reset(runs_token)
        _scope_task.reset(task_token)
        _scope.reset(token)
        outer = _taken.get()
        if outer is not None:
            # The enclosing call has the restored keys from the earlier attempt.
            outer.extend(taken[len(restored) :])


def _langgraph_task() -> str | None:
    """Return the checkpoint namespace of the LangGraph task the code runs in.

    It names the task's ID, which LangGraph keeps when it runs the task again
    from its checkpoint.
    """
    config = var_child_runnable_config.get() or {}
    return (config.get("metadata") or {}).get("langgraph_checkpoint_ns")


def _subgraph_runs() -> str:
    """Return the numbers of the subgraph runs the current code runs in.

    LangGraph numbers the subgraph runs that one node, task or entrypoint
    starts, in the order they start, and adds the number of each run after
    the first to its checkpoint namespace. Only the runs started below the
    task of the current scope count (see :func:`call_scope`), so parallel
    runs of one graph keep their calls apart even when they reach the same
    input in another order after continue-as-new, when the calls before it
    come from the cache. A run of a graph from :func:`graph` is counted by
    its graph and input instead (see :func:`graph_run`), since the order
    its runs start in can change after continue-as-new too. An entrypoint
    invoked again keeps its key (see :func:`invocation_scope`), and its
    calls count from its own task.
    """
    namespace = _langgraph_task() or ""
    outer = _scope_task.get()
    if not outer or not namespace.startswith(outer):
        return ".".join(part for part in namespace.split("|") if part.isdigit())
    parts = namespace[len(outer) :].split("|")
    run = _run_key.get()
    if run is None or run[0] != outer or len(parts) < 2:
        return ".".join(part for part in parts if part.isdigit())
    # parts[1] is the run's number, if it is not the task's first run.
    inner = parts[2:] if parts[1].isdigit() else parts[1:]
    return ".".join([run[1], *(part for part in inner if part.isdigit())])


@contextmanager
def graph_run(name: str, value: Any) -> Generator[None, None, None]:
    """Count the calls of a run of the graph ``name`` by its input.

    A run that a node, task or entrypoint starts gets a key from ``name``,
    its input ``value`` and its place among the identical runs that the
    same attempt of that node, task or entrypoint started, in place of the
    number LangGraph gives it in the order the runs start. So runs with
    other input keep their calls apart in every order, identical runs are
    told apart by their order, and a resumed attempt gives its runs the
    same keys again. A run started outside a node, task or entrypoint keeps
    its keys.
    """
    outer, runs = _scope_task.get(), _runs.get()
    if _langgraph_task() is None or not outer or runs is None:
        yield
        return
    base = _scope_key(f"graph:{name}", (value,), {})
    n = runs.get(base, 0)
    runs[base] = n + 1
    key = sha256(f"{_scope.get()}/{base}#{n}".encode()).hexdigest()[:16]
    token = _run_key.set((outer, key))
    try:
        yield
    finally:
        _run_key.reset(token)


def _retire(keys: list[str]) -> None:
    """Mark the results of the calls under ``keys`` stale."""
    run = _counting_run()
    if run is not None:
        run.stale.update(key for key in keys if key in run.results)


def _reclaim(keys: list[str]) -> None:
    """Take back the places of the calls under ``keys`` that are still free.

    LangGraph restores those calls from a checkpoint without making them,
    so they keep their places, and their results stay for the next run.
    The enclosing call holds those places again too.
    """
    run, taken = _counting_run(), _taken.get()
    if run is None:
        return
    for key in keys:
        base, sep, n = key.rpartition("#")
        base, place = (base, int(n)) if sep else (key, 0)
        places = run.free.get(base)
        if places and place in places:
            places.remove(place)
            heapify(places)
            if taken is not None:
                taken.append(key)


def _restart(keys: list[str]) -> None:
    """Count the calls under ``keys`` from their first place again.

    The places they still hold count as given back, so an enclosing
    invocation that fails later gives each place back once (see
    :func:`invocation_scope`).
    """
    run = _counting_run()
    if run is None:
        return
    returned = _returned.get()
    if returned is not None:
        for key in dict.fromkeys(keys):
            base, sep, n = key.rpartition("#")
            base, place = (base, int(n)) if sep else (key, 0)
            if place not in run.free.get(base, ()):
                returned.append(key)
    for key in keys:
        base, sep, _ = key.rpartition("#")
        base = base if sep else key
        run.uses.pop(base, None)
        run.free.pop(base, None)


def _reruns(keys: list[str]) -> list[str]:
    """Return the keys among ``keys`` of calls that LangGraph makes again on resume.

    Those calls were made in a graph compiled with ``checkpointer=False``,
    which LangGraph runs again from its start when it resumes the node, task
    or entrypoint that ran it, so it restores none of them.
    """
    run = _counting_run()
    if run is None:
        return []
    return [key for key in dict.fromkeys(keys) if key in run.rerun]


def _give_back(keys: list[str]) -> None:
    """Give back the places that the calls under ``keys`` still hold."""
    run = _counting_run()
    if run is None:
        return
    for key in keys:
        base, sep, n = key.rpartition("#")
        base, place = (base, int(n)) if sep else (key, 0)
        if place < run.uses.get(base, 0) and place not in run.free.get(base, ()):
            release(key)


def task_id(func: Any) -> str:
    """Return the fully-qualified module.qualname for a function.

    Raises ValueError for functions that cannot be identified unambiguously
    (lambdas, closures, __main__ functions).
    """
    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None) or getattr(func, "__name__", None)

    if module is None or qualname is None:
        raise ValueError(
            f"Cannot identify task {func}: missing __module__ or __qualname__. "
            "Tasks must be defined at module level."
        )
    if module == "__main__":
        raise ValueError(
            f"Cannot identify task {qualname}: defined in __main__. "
            "Tasks must be importable from a named module."
        )
    if "<locals>" in qualname:
        raise ValueError(
            f"Cannot identify task {qualname}: closures/local functions are not supported. "
            "Tasks must be defined at module level."
        )
    return f"{module}.{qualname}"


def _canonical(value: Any) -> Any:
    """Return a JSON form of ``value`` that is the same in every process.

    ``str()`` can depend on set order or object identity, so models,
    dataclasses and sets give their class and contents instead. The class
    keeps them apart from a plain dict or list with the same contents.
    """
    cls = type(value)
    try:
        if isinstance(value, (set, frozenset)):
            contents: Any = sorted(
                value, key=lambda item: dumps(item, sort_keys=True, default=_canonical)
            )
        elif isinstance(value, BaseModel):
            contents = dict(value)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            contents = {
                f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)
            }
        else:
            return str(value)
    except Exception:
        return str(value)
    return {"__class__": f"{cls.__module__}.{cls.__qualname__}", "__value__": contents}


def _stable(value: Any, enclosing: frozenset[int] = frozenset()) -> Any:
    """Return a JSON form of ``value`` that is the same in every process.

    Containers, enums, dataclasses and Pydantic models give their class and
    contents; the standard library's numbers, dates, UUIDs and paths their
    class and string form; functions and classes their qualified name. Any
    other object, a number type of its own included, gives its class alone,
    since its ``str()`` can show its address, which differs on another
    Worker: calls that differ only in such values are told apart by their
    order. Unlike :func:`cache_key`, which keeps the form earlier versions
    wrote, this never falls back to ``str()``.
    """
    if value is None or (
        isinstance(value, (bool, int, float, str)) and not isinstance(value, Enum)
    ):
        return value
    cls = type(value)
    name = f"{cls.__module__}.{cls.__qualname__}"
    if isinstance(value, Enum):
        return [name, _stable(value.value, enclosing)]
    if isinstance(value, (bytes, bytearray)):
        return [name, value.hex()]
    if isinstance(
        value, (complex, Decimal, Fraction, date, time, timedelta, UUID, PurePath)
    ):
        return [name, str(value)]
    if callable(value) and hasattr(value, "__qualname__"):
        return [name, f"{getattr(value, '__module__', None)}.{value.__qualname__}"]
    if id(value) in enclosing:
        return [name]
    enclosing |= {id(value)}
    if isinstance(value, BaseModel):
        return [name, [[k, _stable(v, enclosing)] for k, v in value]]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            name,
            [
                [f.name, _stable(getattr(value, f.name, None), enclosing)]
                for f in dataclasses.fields(value)
            ],
        ]
    if isinstance(value, Mapping):
        items = [
            [_stable(k, enclosing), _stable(v, enclosing)] for k, v in value.items()
        ]
        return [name, sorted(items, key=dumps)]
    if isinstance(value, (list, tuple, deque)):
        return [name, [_stable(item, enclosing) for item in value]]
    if isinstance(value, (set, frozenset)):
        return [name, sorted((_stable(item, enclosing) for item in value), key=dumps)]
    return [name]


def _scope_key(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Return the key that calls of the workflow-side ``name`` with this input share."""
    form = dumps(["call_scope", name, _stable(args), _stable(kwargs)])
    # Hex, like a cache key, so release() can split off the place. The form
    # never matches the one cache_key() hashes for an Activity call.
    return sha256(form.encode()).hexdigest()[:32]


def cache_key(
    task_id: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    context: Any = None,
) -> str:
    """Build a cache key from the full task identifier, arguments, and runtime context."""
    try:
        key_str = dumps(
            [task_id, args, kwargs, context], sort_keys=True, default=_canonical
        )
    except (TypeError, ValueError):
        key_str = repr([task_id, args, kwargs, context])
    return sha256(key_str.encode()).hexdigest()[:32]


def cache_lookup(key: str) -> dict[str, Any] | None:
    """Return the entries an earlier run cached for the call ``key``, or None.

    They are served once: they move to this run's results, so they still
    travel to the next run, and a repeat of the call executes. A stale
    result (see :func:`call_scope`) is dropped: the call is being made
    again, so it runs. The run still holds the call, so a cache passed
    again does not bring the result back.
    """
    run = _run_cache()
    if key in run.stale:
        run.stale.discard(key)
        run.results[key] = {}
        return None
    entries = run.carried.pop(key, None)
    if entries is not None:
        run.results[key] = entries
    return entries


def cache_put(key: str, entries: dict[str, Any]) -> None:
    """Store this run's result of the call ``key``, replacing an earlier one."""
    run = _run_cache()
    run.carried.pop(key, None)
    run.results[key] = entries
