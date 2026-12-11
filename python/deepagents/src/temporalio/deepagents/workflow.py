"""Workflow-side surface: the failure type, the dispatch helpers, and the runner.

Everything here runs *inside* the workflow. The dispatch helpers
(:func:`call_model` / :func:`call_tool` / :func:`call_backend_op`) are the single
choke point through which the in-workflow model / tool / backend stubs reach
their activities. Every dispatch runs its own Activity; only executions
recorded before the ``deepagents.retire-result-cache`` patch consult the
legacy continue-as-new result cache during replay.

:func:`run_deep_agent` is the optional driver that adds continue-as-new
state-carry around a native ``agent.ainvoke(...)`` — plain ``agent.ainvoke(...)``
still works without it.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import importlib
import json
import warnings
from collections.abc import Generator, Mapping
from typing import TYPE_CHECKING, Any

from temporalio import workflow
from temporalio.deepagents import _activity, _serde
from temporalio.exceptions import ApplicationError, is_cancelled_exception

if TYPE_CHECKING:
    from langchain_core.language_models import ModelProfile

# Reserved key under which the CAN result cache rides inside a state snapshot.
_CACHE_KEY = "__temporal_cache__"
_INPUT_CARRIED_KEY = "__temporal_input_in_transcript__"

_CONTINUE_INPUT_UNSET = object()

# Patch id for naming overlapping model Activities by the call they answer (see
# _model_activity_id). Runs recorded before it use the SDK's sequence ids.
_CALL_IDENTITY_PATCH = "deepagents.parallel-model-call-lanes"


@dataclasses.dataclass
class _ModelDispatches:
    """One run's model dispatch state, for naming overlapping model Activities."""

    in_flight: int = 0
    named: bool | None = None
    """The patch answer, asked once, at the first overlapping dispatch."""
    calls: dict[str, int] = dataclasses.field(default_factory=dict)
    """Model calls dispatched so far on each lane (see ``_call_lane``)."""


# The ids of the tool calls the current code runs under, outermost first: a
# sub-agent started by the ``task`` tool call ``call_1`` runs under
# ``("call_1",)``. Set by the ``BaseTool`` patch in ``_tools``. Tool call ids
# come from model responses, which replay from history, so the path replays
# identically however the lanes interleave.
_TOOL_CALL_PATH: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "temporal_deepagents_tool_call_path", default=()
)


@contextlib.contextmanager
def tool_call_scope(tool_call_id: str | None) -> Generator[None, None, None]:
    """Run the enclosed code under the tool call ``tool_call_id``."""
    if not tool_call_id:
        yield
        return
    token = _TOOL_CALL_PATH.set((*_TOOL_CALL_PATH.get(), tool_call_id))
    try:
        yield
    finally:
        # A coroutine closed outside its task (workflow eviction) finishes in
        # another context, where the token does not apply and nothing leaks.
        with contextlib.suppress(ValueError):
            _TOOL_CALL_PATH.reset(token)


def _call_lane() -> str:
    """The lane of the model call being made: its agent and tool call path.

    One lane's model calls run one after another, so a call is named by its
    lane and its position on it. Both replay identically: the agent name is
    ``lc_agent_name`` from the run config (``create_agent`` sets it for each
    sub-agent), and the path holds tool call ids from recorded model
    responses.
    """
    try:
        with workflow.unsafe.imports_passed_through():
            from langchain_core.runnables.config import ensure_config

        agent = (ensure_config().get("metadata") or {}).get("lc_agent_name")
    except Exception:
        agent = None
    return json.dumps([str(agent or ""), *_TOOL_CALL_PATH.get()], separators=(",", ":"))


# Per-run state lives on the workflow instance itself: it is created and
# dropped with the run (an evicted run replays on a new instance with fresh
# state), and the SDK runs one activation of a run at a time, so it needs no
# lock. A workflow class whose instances take no new attributes (custom
# ``__slots__``) keeps the SDK's sequence ids.
_DISPATCHES_ATTR = "_temporal_deepagents_model_dispatches"


def _run_dispatches() -> _ModelDispatches | None:
    """This run's dispatch state, or None if the instance cannot hold it."""
    instance = workflow.instance()
    state = getattr(instance, _DISPATCHES_ATTR, None)
    if isinstance(state, _ModelDispatches):
        return state
    state = _ModelDispatches()
    try:
        setattr(instance, _DISPATCHES_ATTR, state)
    except (AttributeError, TypeError):
        return None
    return state


# Checkpointer classes that keep their state in the workflow's own memory and are
# therefore rehydrated for free by deterministic replay. Anything else does its
# own I/O and is not replay-safe from inside the workflow.
_IN_WORKFLOW_SAVERS = frozenset({"InMemorySaver", "MemorySaver"})


def warn_durable_checkpointer(checkpointer: Any) -> None:
    """Warn when a user hands ``create_deep_agent`` a durable checkpointer.

    The Deep Agents loop runs inside the workflow, so a checkpointer that does
    its own database / disk I/O would run that I/O from workflow code — not
    replay-safe. Direct ``agent.ainvoke`` emits this warning;
    :func:`run_deep_agent` rejects durable checkpointers. Prefer an in-workflow
    ``InMemorySaver`` rehydrated by replay, plus
    :func:`run_deep_agent` for rollover within a long invocation. Conversation
    loops own their between-turn rollover policy.
    """
    if checkpointer is None or checkpointer is False:
        return
    from langgraph.checkpoint.memory import InMemorySaver

    if isinstance(checkpointer, InMemorySaver):
        return
    warnings.warn(
        f"create_deep_agent received a durable checkpointer "
        f"{type(checkpointer).__name__!r}. The agent loop runs inside the "
        f"workflow, so this checkpointer's I/O would run from workflow code, "
        f"which is not replay-safe. Prefer the default in-workflow InMemorySaver "
        f"(rehydrated by replay) plus run_deep_agent(continue_as_new_after=...) "
        f"for long invocations. Conversation loops own between-turn rollover. "
        f"run_deep_agent rejects durable "
        f"checkpointers.",
        stacklevel=3,
    )


class DeepAgentsWorkflowError(ApplicationError):
    """Raised for non-retryable Deep Agents failures surfaced in the workflow.

    This is the type registered in the plugin's
    ``workflow_failure_exception_types``, so a model / tool failure that Temporal
    has exhausted (or an invalid agent configuration) fails the workflow with a
    stable ``ApplicationError.type`` — never a stringified peer exception.
    """

    TYPE = "deepagents.DeepAgentsWorkflowError"

    def __init__(self, message: str, *, non_retryable: bool = True) -> None:
        """Construct the error with the plugin's stable failure ``type``."""
        super().__init__(message, type=self.TYPE, non_retryable=non_retryable)


# ---------------------------------------------------------------------------
# Dispatch helpers (the model / tool / backend choke point)
# ---------------------------------------------------------------------------


def _legacy_lookup(kind: str, name: str, payload: Any) -> tuple[str | None, bool, Any]:
    """Legacy-cache lookup: ``(key, hit, value)``; key is None on new executions."""
    if not _legacy_result_cache():
        return None, False, None
    key = _serde.cache_key(kind, name, payload)
    hit, value = _serde.cache_lookup(key)
    return key, hit, value


def _legacy_result_cache() -> bool:
    """Whether this execution uses the legacy continue-as-new result cache.

    New executions do not cache at all: repeated identical calls are
    legitimate work (a re-issued tool call, a deliberate model resample, a
    re-read after a write), and under the resume-from-transcript
    continue-as-new semantics a continued run never re-executes prior
    dispatches — so a carried cache entry could only ever serve a stale
    result to a genuinely new call. Replay of a single run needs no cache:
    history supplies recorded activity results.

    Patch-gated because histories recorded under the legacy cache contain
    dedup decisions (a repeated call answered with no activity scheduled);
    replaying them without the cache would emit commands history does not
    have.
    """
    return not workflow.patched("deepagents.retire-result-cache")


def _model_activity_id(
    state: _ModelDispatches | None, opts: Mapping[str, Any]
) -> str | None:
    """Name a model Activity by its lane when it overlaps another model call.

    Every model call is the same Activity type, and Temporal does not compare
    Activity inputs on replay, so with the SDK's sequence ids a recorded result
    is delivered by position. Sequential calls cannot change places, but two
    concurrent ones can: when a change in scheduling order (a library upgrade,
    an ``await`` added in middleware) makes two parallel sub-agents schedule in
    the other order, each would silently get the other's result. The SDK does
    compare Activity ids on replay, so naming each call by its lane and its
    position on that lane (see ``_call_lane``) turns that into a
    nondeterminism error. Two indistinguishable calls on the same lane can
    still swap results without detection; their lane and position are equal.

    Only a call dispatched while another model call of the run is in flight is
    named, and the patch is asked at the first such call, so runs that never
    overlap model calls keep sequence ids and record no marker. A run recorded
    before the patch replays it as unset and keeps sequence ids from then on.
    Returns None (keep the SDK default) when the caller set its own
    ``activity_id``.
    """
    if state is None or "activity_id" in opts:
        return None
    lane = _call_lane()
    position = state.calls.get(lane, 0) + 1
    state.calls[lane] = position
    if state.in_flight == 0:
        return None
    if state.named is None:
        state.named = workflow.patched(_CALL_IDENTITY_PATCH)
    if not state.named:
        return None
    activity_id = f"deepagents.model:{lane}:{position}"
    if len(activity_id.encode("utf-8")) > 200:
        # Tool-call ids are provider-supplied; a deep path can exceed the
        # server's Activity id limit. Hash only the lane, keeping the ordinal
        # readable and the result stable across replay and Workflow Reset.
        lane = hashlib.sha256(lane.encode("utf-8")).hexdigest()[:32]
        activity_id = f"deepagents.model:{lane}:{position}"
    return activity_id


async def call_model(
    activity_name: str,
    activity_input: _activity.ModelActivityInput,
    *,
    summary: str,
    **opts: Any,
) -> _activity.ModelActivityOutput:
    """Dispatch one model call as its own Activity."""
    legacy_key, hit, cached = _legacy_lookup(
        "model",
        activity_input.model_name,
        [activity_input.messages, activity_input.tool_schemas],
    )
    if hit:
        return _activity.ModelActivityOutput(message=cached)
    state = _run_dispatches()
    activity_id = _model_activity_id(state, opts)
    if activity_id is not None:
        opts = {**opts, "activity_id": activity_id}
    if state is not None:
        state.in_flight += 1
    try:
        output = await workflow.execute_activity(
            activity_name,
            activity_input,
            result_type=_activity.ModelActivityOutput,
            summary=summary,
            **opts,
        )
    finally:
        if state is not None:
            state.in_flight -= 1
    if legacy_key is not None:
        _serde.cache_put(legacy_key, output.message)
    return output


async def call_tool(
    activity_input: _activity.ToolActivityInput,
    *,
    summary: str,
    **opts: Any,
) -> _activity.ToolActivityOutput:
    """Dispatch one tool call as its own Activity."""
    legacy_key, hit, cached = _legacy_lookup(
        "tool", activity_input.tool_name, activity_input.args
    )
    if hit:
        return _activity.ToolActivityOutput(message=cached)
    activity_input = dataclasses.replace(
        activity_input,
        arg_messages=_serde.find_tool_arg_messages(activity_input.args),
    )
    output = await workflow.execute_activity(
        _activity.INVOKE_TOOL,
        activity_input,
        result_type=_activity.ToolActivityOutput,
        summary=summary,
        **opts,
    )
    if legacy_key is not None:
        _serde.cache_put(legacy_key, output.message)
    return output


async def call_backend_op(
    activity_input: _activity.BackendOpInput,
    *,
    summary: str,
    **opts: Any,
) -> _activity.BackendOpOutput:
    """Dispatch one backend op as its own Activity."""
    legacy_key, hit, cached = _legacy_lookup(
        f"backend:{activity_input.backend_ref}",
        activity_input.op,
        [activity_input.args, activity_input.kwargs],
    )
    if hit:
        return _activity.BackendOpOutput(result=cached)
    output = await workflow.execute_activity(
        _activity.BACKEND_OP,
        activity_input,
        result_type=_activity.BackendOpOutput,
        summary=summary,
        **opts,
    )
    if legacy_key is not None:
        _serde.cache_put(legacy_key, output.result)
    return output


# ---------------------------------------------------------------------------
# run_deep_agent (continue-as-new state carry)
# ---------------------------------------------------------------------------


def _merge_snapshot(input: Any, snapshot: Mapping[str, Any]) -> Any:
    """Prepend a snapshot's carried messages onto the next turn's input.

    The driver's own continue-as-new re-invocation avoids duplicating the
    original prompt: a Mapping input travels without its "messages" key, and
    a bare (non-Mapping) prompt travels as-is with a snapshot marker telling
    this merge not to re-append it (the type must survive for the user's
    ``@workflow.run`` signature). An externally supplied ``state_snapshot``
    plus a fresh input still composes: carried history first, new input
    after. Agents are expected to return the accumulated transcript in
    ``result["messages"]`` (as deepagents/LangGraph reducers do) — the carry
    only strips input messages when the transcript is non-empty.
    """
    raw_prior: Any = snapshot.get("messages") or []
    prior = _serde.load_carried_messages(raw_prior)
    if not prior:
        return input
    if isinstance(input, Mapping):
        merged = dict(input)
        raw_next: Any = input.get("messages") or []
        merged["messages"] = [*prior, *list(raw_next)]
        return merged
    if _INPUT_CARRIED_KEY in snapshot and snapshot[_INPUT_CARRIED_KEY] == input:
        # Internal continue-as-new of a bare prompt: this exact input is
        # already in the transcript; it rode along only to preserve its type.
        # A DIFFERENT bare input (an externally harvested snapshot plus a
        # fresh prompt) falls through and composes as usual.
        return {"messages": prior}
    return {"messages": [*prior, *_as_message_list(input)]}


def _merge_files(input: Any, snapshot: Mapping[str, Any]) -> Any:
    """Restore the agent's state files from a snapshot into the next input.

    The default deepagents ``StateBackend`` keeps what ``write_file`` writes in
    the graph's ``files`` state, which the graph accepts as input. When a
    caller resumes from a snapshot with new input, a file in the new input's
    ``files`` mapping wins over a carried file with the same path; a ``files``
    value that is not a mapping is replaced. A bare input becomes a messages
    input so the files have a place to go. The driver's own carry drops
    ``files`` from the input it re-sends, so there the snapshot is the only
    source.
    """
    carried: Any = snapshot.get("files")
    if not isinstance(carried, Mapping) or not carried:
        return input
    if not isinstance(input, Mapping):
        input = {"messages": _as_message_list(input)}
    merged = dict(input)
    raw_next: Any = input.get("files")
    next_files: Any = raw_next if isinstance(raw_next, Mapping) else {}
    merged["files"] = {**carried, **next_files}
    return merged


def _as_message_list(input: Any) -> list[Any]:
    if isinstance(input, (list, tuple)):
        return list(input)
    return [input]


def get_checkpoint_agent_name(state_snapshot: Mapping[str, Any] | None) -> str | None:
    """Read the agent name from a checkpoint snapshot for workflow dispatch.

    Returns None for an absent snapshot or a legacy transcript snapshot.
    """
    from temporalio.deepagents._checkpoint import _read_checkpoint

    carried = _read_checkpoint(state_snapshot)
    if carried is None:
        return None
    graph = carried.get("graph")
    name = graph.get("name") if isinstance(graph, Mapping) else None
    if not isinstance(name, str) or not name:
        raise DeepAgentsWorkflowError(
            "Deep Agents checkpoint snapshot has no agent name."
        )
    return name


async def run_deep_agent(
    agent: Any,
    input: Any,
    *,
    continue_as_new_after: int | None = None,
    state_snapshot: Mapping[str, Any] | None = None,
    continue_as_new_input: Any = _CONTINUE_INPUT_UNSET,
) -> Any:
    """Run a Deep Agent with checkpoint-based continue-as-new.

    .. warning::
        Continue-as-new through this function is experimental. When it
        triggers and what the snapshot holds may change in future versions.

    The driver pauses a compiled agent before model steps, after all preceding
    tools have finished. When Temporal recommends continue-as-new (or history
    reaches ``continue_as_new_after``), it carries the graph checkpoint into a
    fresh run and resumes the pending model step. Messages, files, todos and
    serializable middleware state survive; todos never control continuation.
    Agent completion hooks run only when the turn actually finishes.

    A completed turn returns its result even when history is large. Conversation
    loops own their between-turn rollover decisions. Application interrupts are
    returned to the caller; these flows require an explicit ``InMemorySaver``
    and a configured ``thread_id`` so the caller can resume. Caller-configured
    static breakpoints disable automatic rollover. Unnamed agents and wrappers
    that do not expose a compiled graph run once. Call ``agent.ainvoke`` directly
    to omit this driver entirely.

    The graph must use an in-memory checkpointer or none; no external checkpoint
    I/O runs inside the workflow. The enclosing ``@workflow.run`` method must
    accept ``(input, state_snapshot=None)`` for automatic rollover. Give each
    such agent a stable, unique ``name``. Use :func:`get_checkpoint_agent_name`
    to route a snapshot when the workflow drives multiple agents. Pass ``continue_as_new_input`` when the agent input differs from
    the workflow input, including every ``Command`` resume. Signal and Update
    handlers run to completion without automatic rollover.

    A checkpoint snapshot resumes the
    interrupted invocation, retaining its remaining recursion budget, and must
    be restored with the same graph and middleware definitions.

    Older histories retain their transcript/todo-based behavior through the
    ``deepagents.checkpoint-continue-as-new`` patch.
    """
    if not workflow.patched("deepagents.checkpoint-continue-as-new"):
        return await _run_deep_agent_legacy(
            agent,
            input,
            continue_as_new_after=continue_as_new_after,
            state_snapshot=state_snapshot,
        )
    if continue_as_new_after is not None and continue_as_new_after <= 0:
        raise DeepAgentsWorkflowError("continue_as_new_after must be positive or None.")
    from temporalio.deepagents._checkpoint import run

    _serde.set_result_cache({})
    carry_options = (
        {}
        if continue_as_new_input is _CONTINUE_INPUT_UNSET
        else {"continue_as_new_input": continue_as_new_input}
    )
    try:
        return await run(
            agent,
            input,
            continue_as_new_after=continue_as_new_after,
            state_snapshot=state_snapshot,
            **carry_options,
        )
    except ApplicationError:
        raise
    except Exception as exc:
        cause = exc.__cause__
        if cause is not None and workflow.is_failure_exception(cause):
            if is_cancelled_exception(cause) and workflow.patched(
                "deepagents.raise-cancellation"
            ):
                raise cause
            raise DeepAgentsWorkflowError(f"Deep Agents run failed: {exc}") from cause
        raise


async def _run_deep_agent_legacy(
    agent: Any,
    input: Any,
    *,
    continue_as_new_after: int | None = None,
    state_snapshot: Mapping[str, Any] | None = None,
) -> Any:
    """Replay the original transcript/todo-based continuation driver.

    .. warning::
        Continue-as-new through this function is experimental. When it
        triggers and what the snapshot holds may change in future versions.

    Once a completed turn leaves pending todos and history has grown past the
    limit, its messages and state files are carried into a fresh run via
    ``workflow.continue_as_new``. Todos are not restored as state:
    ``TodoListMiddleware`` marks them ``OmitFromInput``, so the graph drops
    them from input. Only legacy executions carry the result cache.

    By default (``continue_as_new_after=None``) the limit is the server's own
    recommendation — ``workflow.info().is_continue_as_new_suggested()`` — which
    accounts for both history length and size; this is the recommended mode.
    Pass an explicit ``continue_as_new_after=N`` to trigger on a fixed history
    event count instead. To run an agent with NO continue-as-new behavior, call
    ``agent.ainvoke(...)`` directly rather than using this driver.

    The enclosing ``@workflow.run`` method must accept the continued call — i.e.
    its signature is ``(input, state_snapshot=None)`` — because that is how the
    carried state is threaded into the next run.
    """
    # The carry across continue-as-new derives from the ORIGINAL input:
    # re-threading the merged input would hand a dict to str-typed run
    # signatures and re-prepend carried messages on every later boundary.
    original_input = input
    # Resume path: rehydrate the result cache and fold carried messages in.
    if state_snapshot is not None:
        # Only legacy executions consult the carried cache; on new
        # executions the inbound legacy entries are dead weight, and at the
        # upgrade hop a repeated identical call re-executes (conservative
        # direction) rather than being served a possibly-stale carried result.
        if _legacy_result_cache():
            _serde.set_result_cache(dict(state_snapshot.get(_CACHE_KEY) or {}))
        else:
            _serde.set_result_cache({})
        input = _merge_snapshot(input, state_snapshot)
        input = _merge_files(input, state_snapshot)
    else:
        _serde.set_result_cache({})

    try:
        result = await agent.ainvoke(input)
    except ApplicationError:
        raise
    except Exception as exc:
        # If the framework wrapped a Temporal failure, surface the registered
        # workflow-failure type rather than the framework's generic exception.
        cause = exc.__cause__
        if cause is not None and workflow.is_failure_exception(cause):
            if is_cancelled_exception(cause) and workflow.patched(
                "deepagents.raise-cancellation"
            ):
                raise cause
            raise DeepAgentsWorkflowError(f"Deep Agents run failed: {exc}") from cause
        raise

    if continue_as_new_after is None:
        # Default: follow the server's judgement. The suggestion accounts for
        # history count AND size limits, which a fixed event threshold cannot.
        should_continue = workflow.info().is_continue_as_new_suggested()
    else:
        should_continue = (
            workflow.info().get_current_history_length() >= continue_as_new_after
        )
    if should_continue and _has_pending_work(result):
        carried = _extract_messages(result)
        if not carried:
            # A turn may report pending todos with an empty/pruned transcript;
            # the conversation the agent SAW must still cross the boundary.
            if isinstance(input, Mapping):
                carried = _extract_messages(input)
            else:
                carried = _as_message_list(input)
        # The continued run decodes the snapshot as a dict, where a message
        # would be a dict of its fields; carry messages in their dumpd form.
        snapshot: dict[str, Any] = {"messages": _serde.dump_carried_messages(carried)}
        files: Any = result.get("files")
        if isinstance(files, Mapping):
            # The default StateBackend keeps the agent's files in graph state,
            # not in the transcript, so they need their own place here. An
            # empty mapping is kept too: it still replaces the input's files.
            snapshot["files"] = dict(files)
        if _legacy_result_cache():
            snapshot[_CACHE_KEY] = _serde.result_cache_snapshot() or {}
        # ``continue_as_new`` threads positional args into the next run via
        # ``args=``; the enclosing ``@workflow.run`` receives them as
        # ``(input, state_snapshot)``, so the carried input must keep the
        # user's declared input TYPE (a dict cannot decode into a run method
        # typed for a bare-string prompt). When the transcript already
        # carries the conversation (including the original input messages),
        # a Mapping input travels without its "messages" key, and a
        # non-Mapping input travels as-is with a snapshot marker telling
        # _merge_snapshot not to re-append it. An EMPTY transcript re-sends
        # the input unchanged so the original prompt is never lost.
        carry_input: Any = original_input
        if carried:
            if isinstance(original_input, Mapping):
                carry_input = {
                    k: v for k, v in original_input.items() if k != "messages"
                }
            else:
                snapshot[_INPUT_CARRIED_KEY] = original_input
        if "files" in snapshot and isinstance(carry_input, Mapping):
            # The snapshot holds the files as the turn left them; the original
            # input's copy would overwrite the agent's changes in _merge_files.
            carry_input = {k: v for k, v in carry_input.items() if k != "files"}
        workflow.continue_as_new(args=[carry_input, snapshot])

    return result


def _extract_messages(result: Any) -> list[Any]:
    if isinstance(result, Mapping):
        raw: Any = result.get("messages") or []
        return list(raw)
    return []


def _has_pending_work(result: Any) -> bool:
    """True when the agent left unfinished todos worth carrying past a CAN.

    A finished single-shot run has no pending todos, so this returns False and the
    driver returns the result instead of looping on continue-as-new forever.
    """
    if isinstance(result, Mapping):
        todos: Any = result.get("todos") or []
        return any(
            isinstance(t, Mapping) and t.get("status") not in ("completed", "done")
            for t in todos
        )
    return False


def create_temporal_deep_agent(
    *args: Any,
    activity_options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Build a Deep Agent whose model calls run as durable activities.

    A thin wrapper over ``deepagents.create_deep_agent`` that makes the
    Temporal wiring explicit: a ``model=`` name string is wrapped in
    ``TemporalModel`` carrying this
    agent's ``activity_options`` (``execute_activity`` overrides — timeouts,
    retry policy — for its model calls). Every other argument — tools,
    backend, sub-agents, ``interrupt_on`` — is forwarded unchanged.

    Unmodified ``create_deep_agent(...)`` also works inside a workflow (the
    plugin substitutes the durable model automatically, using the plugin's
    ``model_activity_options``); use this wrapper to scope activity options
    to one agent instead of configuring them plugin-wide.
    """
    with workflow.unsafe.imports_passed_through():
        # importlib keeps this resolution absolute: a static
        # `import deepagents` from inside this same-named package directory
        # is flagged as implicitly relative.
        deepagents_mod: Any = importlib.import_module("deepagents")

    from temporalio.deepagents._model import TemporalModel

    model = args[0] if args else kwargs.pop("model", None)
    if isinstance(model, str):
        model = TemporalModel(
            model=model,
            activity_options=(
                dict(activity_options) if activity_options is not None else None
            ),
        )
    elif activity_options is not None:
        if isinstance(model, TemporalModel):
            model = TemporalModel(
                model=model.model,
                activity_options=dict(activity_options),
                profile=model.profile,
            )
        else:
            raise ValueError(
                "activity_options requires model= to be a model-name string "
                "or a TemporalModel; got "
                f"{type(model).__name__ if model is not None else 'no model'}."
            )
    if args:
        args = (model, *args[1:])
    else:
        kwargs["model"] = model
    return deepagents_mod.create_deep_agent(*args, **kwargs)


async def get_model_profile(
    model: str, *, activity_options: Mapping[str, Any] | None = None
) -> ModelProfile | None:
    """Return the LangChain profile of the Worker's model ``model`` from an Activity.

    Deep Agents sizes summarization from ``model.profile`` (``max_input_tokens``),
    and only the model name reaches the Workflow. Await this before building the
    agent and pass the result to ``TemporalModel(profile=...)``. The profile is
    recorded in History, so a later change on the Worker does not affect runs in
    flight. The Activity runs with the model's activity options, overridden by
    ``activity_options``.
    """
    from temporalio.deepagents._model import _resolve_activity_options

    return await workflow.execute_activity(
        _activity.GET_MODEL_PROFILE,
        model,
        **_resolve_activity_options(model, activity_options),
    )
