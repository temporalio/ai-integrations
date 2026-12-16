"""Replay-stable LangGraph checkpoint ids inside Temporal workflows.

LangGraph mints every checkpoint id with ``uuid6`` — wall-clock time plus
``random`` (``langgraph/checkpoint/base/id.py``) — and derives everything
address-shaped from it: task ids hash the checkpoint id, a task's
``checkpoint_ns`` embeds its task id, and ``Interrupt.id`` (the key a
human-in-the-loop approval is surfaced under) is a hash of that namespace.
The Deep Agents loop runs inside the workflow, so those ids are minted by
workflow code and re-derived on every replay, worker restart, and workflow
eviction: the *same* history then yields a *different* interrupt id, and an
id that left the workflow (a Query result shown to a reviewer, an Update
payload, a log line) no longer matches what the re-executing workflow
computes.

Replay can supply neither wall-clock time nor entropy, so while a worker is
running, :func:`install_checkpoint_id_patch` swaps the ``uuid6`` bindings
LangGraph's checkpoint modules hold for :func:`_workflow_uuid6`, a drop-in
built only from replay-safe inputs. Only workflow runs that carry the
plugin's :class:`CheckpointIdInterceptor` get the drop-in: outside workflows,
in workflows on another Worker of the same process that runs LangGraph
without the plugin, in read-only workflow code such as Query handlers and
Update validators, and while the SDK decodes an Update ahead of its handler
(none of which replays as it ran, so they have nothing to reproduce), the
original ``uuid6`` still answers, so that code is
untouched and leaves no per-run state behind.

The drop-in is gated with ``workflow.patched(PATCH_ID)``, decided at a run's
first recorded mint. A run that minted ids before this change has no marker
there, so it keeps LangGraph's own ``uuid6`` for its whole life, exactly as it
behaved when it was recorded.

The time field carries the workflow's own time, with a per-run floor.
``workflow.time_ns()`` is the current workflow task's *recorded* timestamp:
during replay (and during the re-execution of an evicted run, which replays
each original task with its original timestamp before reaching new events)
it returns exactly the value the original execution saw, so an id minted at
a given point in the code is the same in every execution of that history.
Multiple mints can fall between two events — same timestamp — so each id is
floored past the run's previous one: distinct and string-increasing by
creation, like uuid6 itself. Ids also sort in real uuid6 time range, next to
any unpatched ids they might be compared with.
"""

from __future__ import annotations

import contextvars
import hashlib
import importlib.util
import threading
from typing import Any, cast

from temporalio import workflow
from temporalio.worker import (
    HandleQueryInput,
    HandleUpdateInput,
    Interceptor,
    WorkflowInboundInterceptor,
    WorkflowInterceptorClassInput,
)

_original_uuid6: Any = None
_langgraph_uuid: Any = None
_patched_modules: list[Any] = []
# Active install() nestings: two workers with this plugin can be alive in one
# process, and the first to shut down must not unpatch the survivor.
_patch_depth = 0
# Workers can start and stop on separate event-loop threads. The check of
# ``_original_uuid6``, the LangGraph imports, the rebinding and the depth
# count are one critical section for install and uninstall alike, so two
# installers never both see "unpatched" and the second never saves the
# first one's wrapper as the original.
_patch_lock = threading.Lock()

# Modules whose own ``uuid6`` binding is swapped. Every ``from ... import
# uuid6`` freezes a binding in the importing module, so each holder — the
# defining module included, for importers this version has not seen — is
# rebound individually.
_PATCHED_MODULE_NAMES = (
    "langgraph.checkpoint.base.id",
    "langgraph.checkpoint.base",
    "langgraph.pregel._checkpoint",
)

# Marks runs that mint replay-stable ids. Runs recorded without it keep
# LangGraph's own uuid6, so their replay is unchanged.
PATCH_ID = "deepagents.replay-stable-checkpoint-ids"

# 100-ns ticks between uuid6's epoch (1582-10-15) and the Unix epoch — the
# constant langgraph's own uuid6 adds to Unix 100-ns ticks.
_UUID6_EPOCH_OFFSET_TICKS = 122192928000000000


class _InstanceState:
    """Highest tick minted so far by one workflow *instance*, and its gate.

    Owned by that instance's :class:`CheckpointIdInterceptor` inbound
    interceptor, so it lives exactly as long as the instance and is freed
    with it whether or not the run method was ever reached (a start payload
    that fails to decode never gets there). Per instance, not per run,
    because one process can hold two live instances of one run (a
    workflow-task timeout moves a run to another Worker while the first
    still caches its instance, or a Replayer re-executes it), and one
    instance must not reset or advance the other's floor.
    """

    __slots__ = ("enabled", "handler", "last_tick")

    def __init__(self) -> None:
        self.last_tick = 0
        # ``workflow.patched(PATCH_ID)``, asked at the first recorded mint.
        self.enabled: bool | None = None
        # "update" inside an Update handler and the tasks it starts; "query"
        # in a Query's task, through the SDK's handling of its result or
        # failure. The SDK decodes and validates an Update in the same task
        # before the handler, and those steps do not replay as they ran (a
        # rejected Update leaves no event, a validated one is decoded again);
        # a Query does not replay at all.
        self.handler: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "temporalio_deepagents_checkpoint_handler", default=None
        )


# The instance's state lives on the SDK's per-instance workflow runtime, which
# every piece of that instance's code sees: the constructor, the run method,
# handlers, and any task they start, even one that copied another context.
# Nothing depends on the ``workflow.info()`` result, which an outbound
# interceptor may replace.
_RUNTIME_STATE_ATTR = "_temporal_deepagents_checkpoint_id_state"


def _uuid6_int(tick: int, node: int, clock_seq: int) -> int:
    """Pack a 60-bit tick, 48-bit node and 14-bit clock_seq into uuid6's layout.

    Field packing copied from ``langgraph.checkpoint.base.id.uuid6`` so the
    string form is indistinguishable from an unpatched id: the tick is split
    around the version nibble exactly as uuid6 splits a timestamp, which
    keeps string order identical to tick order.
    """
    time_high_and_time_mid = (tick >> 12) & 0xFFFFFFFFFFFF
    time_low_and_version = tick & 0x0FFF
    value = time_high_and_time_mid << 80
    value |= time_low_and_version << 64
    value |= (clock_seq & 0x3FFF) << 48
    value |= node & 0xFFFFFFFFFFFF
    return value


def _run_id_bits(run_id: str) -> tuple[int, int]:
    """Derive (node, clock_seq) bits from a run id treated as opaque text.

    Run ids are not assumed to be UUIDs or any other format; hashing makes
    the mapping total and uniform.
    """
    digest = hashlib.sha256(run_id.encode()).digest()
    return (
        int.from_bytes(digest[:6], "big"),
        int.from_bytes(digest[6:8], "big") & 0x3FFF,
    )


def _workflow_uuid6(
    state: _InstanceState, node: int | None = None, clock_seq: int | None = None
) -> Any:
    """Drop-in for LangGraph's ``uuid6`` whose value depends only on the code path.

    The id keeps uuid6's exact bit layout and version, so checkpoint ids keep
    the properties LangGraph relies on: unique within a run, and
    string-ordered by creation (``InMemorySaver`` resolves a thread's latest
    checkpoint with ``max()``). Only the inputs change:

    - the 60-bit time field carries ``workflow.time_ns()`` (uuid6's 100ns
      ticks) instead of wall-clock time, floored past the run's previous
      tick so bursts between two events stay distinct. That timestamp comes
      from the recorded history, so re-execution — replay, worker restart,
      eviction — re-derives the same value at the same point in the code
      (see the module docstring);
    - the 48-bit node field is fixed per run, derived from the run id
      recorded on the run's ``WorkflowExecutionStarted`` event
      (``Info.original_execution_run_id``), so different executions of the
      same workflow — a retry, a cron run, a continue-as-new run each record
      a new started event — mint different ids without drawing from the
      workflow RNG (which would couple checkpoint ids to unrelated user
      code's randomness). A reset copies that event into the new run, so
      the copied history re-derives the ids the original run minted (and
      any approval already recorded against them still matches) instead of
      hashing the new run id. LangGraph normally passes ``clock_seq=step``,
      so two runs alive at the same moment differ in those 48 hash bits —
      distinct with overwhelming probability, not by construction.

    Args:
        state: The minting instance's tick floor.
        node: Passed through by LangGraph as ``None`` (uuid6's random-node
            default); hashed from the run id when absent.
        clock_seq: LangGraph always passes the superstep here; hashed from
            the run id only to mirror the original signature.
    """
    # Preserved across reset; equal to the run id otherwise.
    run_id = workflow.info().original_execution_run_id
    # uuid6 ticks of the workflow's current time. ``workflow.time_ns()`` is
    # the current activation's recorded timestamp — original on first pass,
    # the same recorded value on every re-execution — so ids land in the
    # same time range as unpatched uuid6 ids and order sensibly next to
    # them. The floor advances past the run's previous tick, so mints that
    # fall between two events (same timestamp) stay distinct and increasing.
    tick = max(
        workflow.time_ns() // 100 + _UUID6_EPOCH_OFFSET_TICKS,
        state.last_tick + 1,
    )
    state.last_tick = tick
    run_node, run_clock_seq = _run_id_bits(run_id)
    value = _uuid6_int(
        tick,
        node if node is not None else run_node,
        clock_seq if clock_seq is not None else run_clock_seq,
    )
    return _langgraph_uuid(int=value, version=6)


def _enabled(state: _InstanceState) -> bool:
    """Whether this run mints replay-stable ids, asked once per instance.

    A run that already minted checkpoint ids before this change has no
    marker at that point in its history, so on replay ``workflow.patched``
    answers ``False`` and the run keeps LangGraph's own ``uuid6``.
    """
    if state.enabled is None:
        try:
            state.enabled = workflow.patched(PATCH_ID)
        except AttributeError:
            # A mint in an interceptor's ``init()`` runs while the SDK builds
            # the instance, before an activation exists to record the marker
            # in (the SDK has already memoized the patch by then). The same
            # happens on replay, so the run keeps LangGraph's own ``uuid6``
            # for its whole life, live and on replay alike.
            state.enabled = False
    return state.enabled


def install_checkpoint_id_patch() -> None:
    """Point LangGraph's checkpoint-id mint at the replay-safe drop-in.

    Every module in ``_PATCHED_MODULE_NAMES`` is imported and verified to
    still bind the original function *before* anything is rebound, and a
    failure leaves no half-applied patch. With LangGraph installed, a moved
    module or renamed binding raises ``AttributeError`` at worker startup
    instead of degrading into silently nondeterministic ids; plain
    ``ImportError`` is raised only when LangGraph itself is absent, which the
    plugin treats as "nothing to patch". Idempotent, and safe under
    overlapping install/uninstall pairs; pair with
    :func:`uninstall_checkpoint_id_patch`.
    """
    with _patch_lock:
        _install_locked()


def _install_locked() -> None:
    global _original_uuid6, _langgraph_uuid, _patched_modules, _patch_depth
    if _original_uuid6 is not None:
        _patch_depth += 1
        return
    if importlib.util.find_spec("langgraph") is None:
        raise ImportError("langgraph is not installed")
    try:
        id_module = importlib.import_module("langgraph.checkpoint.base.id")
        original = id_module.uuid6
        modules = [id_module]
        for name in _PATCHED_MODULE_NAMES[1:]:
            module = importlib.import_module(name)
            if getattr(module, "uuid6", None) is not original:
                raise AttributeError(
                    f"{name} does not bind langgraph.checkpoint.base.id.uuid6"
                )
            modules.append(module)
    except AttributeError:
        raise
    except ImportError as exc:
        # LangGraph is installed (checked above), so this import can only
        # fail because the layout changed — surface it, don't swallow it.
        raise AttributeError(
            f"the LangGraph checkpoint-id modules moved ({exc})"
        ) from exc
    _langgraph_uuid = id_module.UUID
    _original_uuid6 = original
    _patch_depth = 1

    def patched_uuid6(node: int | None = None, clock_seq: int | None = None) -> Any:
        # Inert outside workflows: the same worker process may run plain
        # client- or activity-side LangGraph code, which keeps real uuid6.
        # Inert in Queries, in read-only workflow code (Update validators)
        # and while the SDK decodes and validates an Update ahead of its
        # handler: that code does not replay as it ran, so a mint there must
        # not advance the floor recorded code re-derives from, nor decide or
        # record the patch marker. Inert in a workflow without CheckpointIdInterceptor (another
        # Worker in this process running LangGraph without the plugin): its
        # runtime carries no state. Delegates to the local ``original``, not
        # the module global, so a reference imported while patched
        # (``from ... import uuid6``) keeps working after the last worker
        # uninstalls the patch.
        if workflow.in_workflow() and not workflow.unsafe.is_read_only():
            state = getattr(workflow._Runtime.current(), _RUNTIME_STATE_ATTR, None)
            # The workflow sandbox can import this module separately from the
            # worker's patch closure, so isinstance(state, _InstanceState)
            # would reject a valid state created by the other module instance.
            if state is not None:
                instance = cast(_InstanceState, state)
                handler = instance.handler.get()
                recorded = handler == "update" or (
                    handler is None and workflow.current_update_info() is None
                )
                if recorded and _enabled(instance):
                    return _workflow_uuid6(instance, node, clock_seq)
        return original(node, clock_seq)

    for module in modules:
        setattr(module, "uuid6", patched_uuid6)
    _patched_modules = modules


def uninstall_checkpoint_id_patch() -> None:
    """Restore the original ``uuid6`` bindings.

    Restore only when the last overlapping install has uninstalled.
    """
    with _patch_lock:
        _uninstall_locked()


def _uninstall_locked() -> None:
    global _original_uuid6, _langgraph_uuid, _patched_modules, _patch_depth
    if _original_uuid6 is None:
        return
    _patch_depth -= 1
    if _patch_depth > 0:
        return
    for module in _patched_modules:
        setattr(module, "uuid6", _original_uuid6)
    _original_uuid6 = None
    _langgraph_uuid = None
    _patched_modules = []
    _patch_depth = 0


class CheckpointIdInterceptor(Interceptor):
    """Enable replay-stable checkpoint ids for a run, for its instance's lifetime."""

    def workflow_interceptor_class(
        self, input: WorkflowInterceptorClassInput
    ) -> type[WorkflowInboundInterceptor]:
        """Return an inbound interceptor that owns the instance's tick floor."""

        class Inbound(WorkflowInboundInterceptor):
            # One inbound interceptor is built per workflow instance, so its
            # state is the instance's own. A newly constructed instance
            # re-executes its run from the start (first task after an
            # eviction, every replay), so the tick floor starts at 0 with it
            # to re-derive the same ids.
            def __init__(self, next: WorkflowInboundInterceptor) -> None:
                super().__init__(next)
                self._state = _InstanceState()
                # The SDK builds the interceptor chain with the instance's
                # runtime current, before the workflow's __init__ runs, so
                # constructor mints find the state too.
                runtime = workflow._Runtime.maybe_current()
                if runtime is not None:
                    setattr(runtime, _RUNTIME_STATE_ATTR, self._state)

            async def handle_update_handler(self, input: HandleUpdateInput) -> Any:
                # Runs in the Update's own task, after its arguments were
                # decoded and validated; the handler and the tasks it starts
                # see the flag, the steps before it do not.
                self._state.handler.set("update")
                return await self.next.handle_update_handler(input)

            async def handle_query(self, input: HandleQueryInput) -> Any:
                # The SDK turns the Query's result or failure into a response
                # in the same task, outside its read-only scope.
                self._state.handler.set("query")
                return await self.next.handle_query(input)

        return Inbound
