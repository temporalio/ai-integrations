"""The activities that carry every nondeterministic Deep Agents operation.

The Deep Agents control loop runs *inside* the workflow; the operations that
must not run there — talking to an LLM, executing a tool that does real I/O, or
touching a real filesystem / shell backend — are moved out to these activities.

Each activity is a method on :class:`DeepAgentActivities` so the worker-only
dependencies (the ``model_provider`` that builds real chat models from a name,
the streaming batch interval) can be captured on the instance rather than
smuggled through activity inputs. API keys therefore live on the worker, never
in a workflow input or in history.

Every method:

* takes a single serializable dataclass in and returns a single dataclass out
  (LangChain objects travel as their ``dumpd`` JSON form via
  :mod:`temporalio.deepagents._serde`);
* translates the LLM SDK's HTTP error into Temporal's retry contract so a 429
  honors the upstream ``retry-after`` instead of hammering it;
* heartbeats on a background task so a slow (thinking-mode / long-context) call
  is not mistaken for a stuck worker — and so cancellation can reach it, since
  a Python activity observes cancellation only through a heartbeat response.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import dataclasses
import functools
import importlib
import inspect
import threading
from collections.abc import Mapping, Sequence
from datetime import timedelta
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable

from temporalio import activity
from temporalio.deepagents import _serde
from temporalio.exceptions import ApplicationError

if TYPE_CHECKING:
    from langchain_core.runnables import Runnable, RunnableConfig

    from temporalio.deepagents._callbacks import CallbackFactory

# Activity type names. The workflow dispatches by these strings, so the
# in-workflow model / tool stubs never import the activity class itself.
INVOKE_MODEL = "deepagents.invoke_model"
INVOKE_TOOL = "deepagents.invoke_tool"
BACKEND_OP = "deepagents.backend_op"
GET_MODEL_PROFILE = "deepagents.get_model_profile"

CONTEXT_OVERFLOW_ERROR_TYPE = "deepagents.ContextOverflowError"
"""``ApplicationError.type`` of a model call the provider rejected as too long."""


# Default heartbeat timeout for model calls (``invoke_model``, streamed or not,
# and ``get_model_profile``), applied by the model dispatch seam via
# :func:`apply_default_heartbeat_timeout` (user-supplied options always win,
# including an explicit ``heartbeat_timeout=None`` opt-out). Tools and backend
# operations run arbitrary application code, so they get no default: their
# activities still auto-heartbeat, but only when the caller configures
# ``heartbeat_timeout`` explicitly. Model calls go through LangChain, which
# runs sync implementations on worker threads, so the heartbeat task below keeps
# beating however slow the call is. A synchronous ``model_provider`` is called
# on the event loop unless the worker opts in to a thread (see
# ``DeepAgentsPlugin(model_provider_in_thread=...)``), because providers may
# bind to the running loop. (A model or provider that blocks the loop starves
# any heartbeat timeout, this default included.) Without a timeout the
# server cannot tell a crashed worker from a slow call until start-to-close
# (five minutes for a model call), and cancellation never reaches the call at
# all, because a Python activity observes cancellation solely through a
# heartbeat response.
# Ten seconds, as in the repository's other plugins (#491).
DEFAULT_HEARTBEAT_TIMEOUT = timedelta(seconds=10)


def apply_default_heartbeat_timeout(opts: dict[str, Any]) -> None:
    """Set ``heartbeat_timeout`` unless already configured, capped by the
    schedule's own close timeouts.

    The plugin, not server-side normalization, defines the relationship: the
    heartbeat timeout never outlives ``start_to_close_timeout`` or
    ``schedule_to_close_timeout`` (whichever are set), so a short activity gets
    a proportionally short heartbeat timeout rather than a value the platform
    would have to clamp. Call this after those defaults are resolved.
    """
    if "heartbeat_timeout" in opts:
        return
    # A zero close timeout is unset to the server, which then enforces the
    # other one; capping by zero would zero the heartbeat timeout and turn the
    # default off. Cap only by the close timeout that is in force.
    caps = [
        timeout
        for timeout in (
            opts.get("start_to_close_timeout"),
            opts.get("schedule_to_close_timeout"),
        )
        if timeout
    ]
    opts["heartbeat_timeout"] = (
        min(DEFAULT_HEARTBEAT_TIMEOUT, *caps) if caps else DEFAULT_HEARTBEAT_TIMEOUT
    )


# ---------------------------------------------------------------------------
# Boundary payloads
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ModelActivityInput:
    """A single LLM request.

    ``model_name`` is resolved to a real model by the worker's
    ``model_provider``; the workflow never ships credentials.
    """

    model_name: str
    messages: list[Any]
    """Messages in ``langchain_core.load.dumpd`` form."""
    tool_schemas: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    """OpenAI-format tool advertisements (name + description + argument schema)."""
    bind_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    """A stripped ``RunnableConfig`` (see :func:`_serde.strip_runnable_config`)."""


@dataclasses.dataclass
class ModelActivityOutput:
    """The model's reply.

    ``message`` is an ``AIMessage`` in ``dumpd`` form, carrying tool calls,
    usage, and response metadata.
    """

    message: Any


@dataclasses.dataclass
class ToolActivityInput:
    """One tool execution routed to an activity."""

    tool_name: str
    tool_call_id: str
    args: dict[str, Any]
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    # The path and class name of each LangChain message in ``args``, from
    # ``_serde.find_tool_arg_messages``. Input from older workflow code lacks it
    # and passes through unchanged.
    arg_messages: list[tuple[list[str | int], str]] = dataclasses.field(
        default_factory=list
    )


@dataclasses.dataclass
class ToolActivityOutput:
    """A tool result as a ``ToolMessage`` in ``dumpd`` form."""

    message: Any


@dataclasses.dataclass
class BackendOpInput:
    """A single filesystem / shell / store operation for a wrapped backend."""

    backend_ref: str
    """Backend reference; instance wrappers resolve it in the local registry."""
    op: str
    """Backend method name, e.g. ``ls`` / ``read_file`` / ``write_file`` / ``execute``."""
    args: list[Any] = dataclasses.field(default_factory=list)
    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    backend_factory: str | None = None
    """Worker-configured factory name; when set, bypasses the local registry."""
    factory_argument: Any = None
    """Serializable argument passed to the factory on each activity attempt."""


@dataclasses.dataclass
class BackendOpOutput:
    """The backend operation's return value.

    Deepagents protocol dataclasses (``WriteResult`` / ``ReadResult`` / …)
    ride in the tagged form produced by ``_serde.dump_backend_result`` so the
    in-workflow stub can rebuild the real type; plain JSON values pass
    through unchanged.
    """

    result: Any


# ---------------------------------------------------------------------------
# Heartbeating + error translation
# ---------------------------------------------------------------------------


def _snapshot(details: tuple[Any, ...]) -> tuple[Any, ...]:
    """Freeze mutable details where possible without breaking valid heartbeats."""
    try:
        return copy.deepcopy(details)
    except Exception:
        # A custom payload converter may handle objects deepcopy cannot copy.
        # Preserve the previous heartbeat behavior for those objects.
        return details


def _auto_heartbeater(fn: Callable) -> Callable:
    """Heartbeat at half the configured ``heartbeat_timeout`` while ``fn`` runs.

    Long LLM calls (thinking mode, long context, streaming accumulation) can run
    well past a scheduler's patience; without a heartbeat Temporal would cancel
    them and surface a ``HeartbeatTimeoutError`` instead of the real problem.
    """

    @wraps(fn)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        heartbeat_timeout = activity.info().heartbeat_timeout
        beat_task: asyncio.Task | None = None
        token = None
        if heartbeat_timeout:
            interval = heartbeat_timeout.total_seconds() / 2
            # Temporal keeps only the latest heartbeat's details, so a timer
            # beat with no details would overwrite a checkpoint the
            # application saved with ``activity.heartbeat(...)``. Record the
            # latest application details (starting from the previous
            # attempt's) and repeat them on every timer beat.
            context = activity._Context.current()  # pyright: ignore[reportPrivateUsage]
            send = context.heartbeat
            # A caller may mutate a progress object after reporting it. Keep
            # the last reported value, not references to live backend state.
            latest: list[tuple[Any, ...]] = [
                _snapshot(tuple(activity.info().heartbeat_details))
            ]
            if send is not None:

                def record(*details: Any) -> None:
                    # The worker encodes details later, on its own task, so
                    # send the snapshot too: an edit made before then must
                    # not reach this heartbeat either.
                    latest[0] = _snapshot(details)
                    send(*latest[0])

                token = activity._Context.set(  # pyright: ignore[reportPrivateUsage]
                    dataclasses.replace(context, heartbeat=record)
                )

            async def beat() -> None:
                while True:
                    if send is not None:
                        send(*latest[0])
                    await asyncio.sleep(interval)

            beat_task = asyncio.create_task(beat())
        try:
            return await fn(*args, **kwargs)
        finally:
            if token is not None:
                activity._Context.reset(token)  # pyright: ignore[reportPrivateUsage]
            if beat_task is not None:
                beat_task.cancel()
                # Let the cancellation land before returning so no pending task
                # outlives the activity (a bare ``cancel()`` leaves the task to
                # be destroyed while pending if the loop shuts down first).
                # ``asyncio.wait`` never re-raises the task's CancelledError.
                await asyncio.wait([beat_task])

    return wrapped


def _is_async_callable(fn: Any) -> bool:
    """Return whether calling ``fn`` only creates a coroutine.

    True for an ``async def``, a bound async method, an object whose
    ``__call__`` is ``async def``, or a ``functools.partial`` of any of these.
    False for a class: calling it runs its synchronous constructor, even when
    its instances are async callables.
    """
    while type(fn) is functools.partial:  # a subclass may override __call__
        fn = fn.func
    if inspect.isclass(fn):
        return False
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None)
    )


async def _call_on_loop(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` on the activity's event loop and await what it returns.

    ``fn`` is positional-only so a backend method's own ``fn=`` keyword
    reaches it unchanged.
    """
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


async def _call_backend(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call a backend method or factory, or the model provider, off the loop.

    A native async callable runs directly on the activity's event loop, so it
    never waits for a free thread in the default executor (which slow
    synchronous model, tool or backend calls may be holding). A synchronous
    callable (``subprocess.run`` in ``LocalShellBackend.execute``, filesystem
    reads) runs on a worker thread so the auto-heartbeater keeps beating. That
    thread gets a copy of the activity context whose heartbeat is handed back
    to the activity's loop: the SDK's heartbeat for an async activity schedules
    a task on the running loop and fails from any other thread. An awaitable
    returned either way is awaited on the loop.

    A thread cannot be stopped, so when the activity is cancelled while the
    synchronous call runs, the cancellation is acknowledged only once the call
    has returned: cleanup that waits for the cancelled activity then never
    overlaps a write still in progress. A call still waiting for a thread when
    the activity is cancelled never starts. ``fn`` is positional-only so a
    backend method's own ``fn=`` keyword reaches it unchanged.
    """
    if _is_async_callable(fn):
        return await _call_on_loop(fn, *args, **kwargs)
    loop = asyncio.get_running_loop()
    context = (
        activity._Context.current()  # pyright: ignore[reportPrivateUsage]
        if activity.in_activity()
        else None
    )
    start_lock = threading.Lock()
    started = False
    cancelled = False
    skipped = False

    def run() -> Any:
        nonlocal started, skipped
        with start_lock:
            # The SDK sets the cancellation event before the cancellation
            # reaches the awaiting task, so check both: work that has not
            # started must not start once the activity is cancelled.
            if cancelled or _cancel_requested(context):
                skipped = True
                return None
            started = True
        # This runs in a copy of the caller's contextvars, so the context
        # set here is seen only by this call.
        if context is not None and context.heartbeat is not None:
            heartbeat = context.heartbeat

            def heartbeat_from_thread(*details: Any) -> None:
                # The backend can mutate progress before the loop handles this
                # callback, so freeze it on the reporting thread as well.
                snapshot = _snapshot(details)
                loop.call_soon_threadsafe(heartbeat, *snapshot)

            activity._Context.set(  # pyright: ignore[reportPrivateUsage]
                dataclasses.replace(context, heartbeat=heartbeat_from_thread)
            )
        try:
            return fn(*args, **kwargs)
        except StopIteration as exc:
            # An executor future cannot hold StopIteration: Python 3.11 then
            # leaves the awaiting future pending forever. Raise what a
            # coroutine raises for it instead.
            # The name only: a repr may show a backend's credentials.
            name = getattr(fn, "__qualname__", type(fn).__qualname__)
            raise RuntimeError(f"{name} raised StopIteration") from exc

    # What asyncio.to_thread does, keeping the executor future so a
    # cancellation can wait for the thread instead of abandoning it.
    future = loop.run_in_executor(
        None, functools.partial(contextvars.copy_context().run, run)
    )
    try:
        result = await asyncio.shield(future)
    except asyncio.CancelledError:
        with start_lock:
            if not started:
                cancelled = True
                future.cancel()
                raise
        while not future.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([future])
        if not future.cancelled() and future.exception() is None:
            leftover = future.result()
            if inspect.iscoroutine(leftover):
                leftover.close()
        raise
    if skipped:
        raise asyncio.CancelledError
    if inspect.isawaitable(result):
        result = await result
    return result


def _cancel_requested(context: Any) -> bool:
    """Return whether the activity of ``context`` has been asked to cancel."""
    if context is None:
        return False
    try:
        return context.cancelled_event.is_set()
    except RuntimeError:  # the SDK creates the event lazily
        return False


def _translate_api_error(exc: Exception) -> ApplicationError | None:
    """Map an LLM SDK HTTP error onto Temporal's retry contract.

    Works by duck typing so neither ``openai`` nor ``anthropic`` needs to be
    imported here: both expose ``status_code`` and ``response.headers``. Returns
    ``None`` when ``exc`` is not a recognizable HTTP status error, so the caller
    can fall through to its generic handling.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        return None
    headers: dict[str, Any] = {}
    response = getattr(exc, "response", None)
    if response is not None:
        headers = dict(getattr(response, "headers", {}) or {})
    # Case-insensitive header access.
    lower = {str(k).lower(): v for k, v in headers.items()}

    retryable = status in (408, 409, 429) or 500 <= status < 600
    should_retry = lower.get("x-should-retry")
    if should_retry == "false":
        retryable = False
    elif should_retry == "true":
        retryable = True

    delay_ms = lower.get("retry-after-ms")
    retry_after = lower.get("retry-after")
    next_delay: timedelta | None = None
    try:
        if delay_ms is not None:
            next_delay = timedelta(milliseconds=int(delay_ms))
        elif retry_after is not None:
            next_delay = timedelta(seconds=int(retry_after))
    except (TypeError, ValueError):
        next_delay = None

    return ApplicationError(
        str(exc),
        type=type(exc).__name__,
        non_retryable=not retryable,
        next_retry_delay=next_delay,
    )


# HTTP statuses and messages that mark a provider's context overflow, as in Deep
# Agents' summarization middleware since 0.7.14. Its check is private and older
# 0.7 releases lack it, so the plugin keeps its own copy.
_CONTEXT_OVERFLOW_STATUSES = frozenset({400, 413, 422})
_CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "contextwindowexceedederror",
    "maximum context length",
    "exceeds the context window",
    "exceeds the available context size",
    "context window exceeded",
    "context limit exceeded",
    "input tokens exceed the configured limit",
    "prompt is too long",
)


def _is_context_overflow(exc: Exception) -> bool:
    """Return whether the provider rejected the request as too long.

    LangChain's ``ContextOverflowError`` covers the typed overflow errors, with
    or without an HTTP status. An OpenAI-compatible server such as vLLM returns
    an ordinary 400 instead, so an error with one of the statuses above whose
    message names an overflow counts too.
    """
    from langchain_core.exceptions import ContextOverflowError

    if isinstance(exc, ContextOverflowError):
        return True
    if getattr(exc, "status_code", None) not in _CONTEXT_OVERFLOW_STATUSES:
        return False
    text = str(exc).lower()
    return any(marker in text for marker in _CONTEXT_OVERFLOW_MARKERS)


def _context_overflow_error(exc: Exception) -> ApplicationError | None:
    """Mark a provider's context-window overflow so the workflow can recover.

    Deep Agents' summarization middleware summarizes older messages and retries
    when a model call fails with ``ContextOverflowError``. The provider's
    exception is only available here, so classify it here and give the failure
    a type the workflow side rebuilds the overflow from. Retrying the same
    request cannot succeed, so it is non-retryable.
    """
    if not _is_context_overflow(exc):
        return None
    return ApplicationError(
        str(exc), type=CONTEXT_OVERFLOW_ERROR_TYPE, non_retryable=True
    )


# ---------------------------------------------------------------------------
# The activities
# ---------------------------------------------------------------------------


class _BackendFactory:
    """Invoke a worker-side backend factory with zero or one argument."""

    def __init__(self, name: str, factory: Callable[..., Any]) -> None:
        self._name = name
        self._factory = factory
        self._accepts_argument = False
        try:
            signature = inspect.signature(factory)
        except (TypeError, ValueError):
            return
        self._accepts_argument = any(
            parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
            for parameter in signature.parameters.values()
        )
        try:
            signature.bind(None) if self._accepts_argument else signature.bind()
        except TypeError as exc:
            raise TypeError(
                f"Backend factory {name!r} must accept zero arguments or one "
                "positional factory_argument."
            ) from exc

    @property
    def is_async(self) -> bool:
        """Whether calling the factory only creates a coroutine."""
        return _is_async_callable(self._factory)

    def __call__(self, argument: Any) -> Any:
        if self._accepts_argument:
            return self._factory(argument)
        if argument is not None:
            raise ApplicationError(
                f"Backend factory {self._name!r} declares no parameters, so it "
                "cannot receive a factory_argument; declare one positional "
                "parameter to accept it.",
                type="DeepAgentsInvalidBackendFactoryArgument",
                non_retryable=True,
            )
        return self._factory()


# Binding options that a provider's ``bind_tools`` converts to its own format
# (Anthropic turns ``"any"`` into ``{"type": "any"}``, OpenAI into
# ``"required"``). Passing them to ``.bind()`` instead skips that conversion.
_TOOL_BIND_KWARGS = ("tool_choice", "parallel_tool_calls")


def _default_model_provider(model_name: str) -> Any:
    """Build a chat model from a name string with LLM-SDK retries disabled.

    Temporal owns retries; the model client must not also retry, or a single
    logical attempt fans out into nested retry storms that Temporal can neither
    see nor bound.
    """
    # Load the provider factory when a model is requested.
    init_chat_model = importlib.import_module("langchain.chat_models").init_chat_model

    return init_chat_model(model_name, max_retries=0)


class DeepAgentActivities:
    """Holds the worker-side dependencies and exposes the activities.

    An instance is created by ``DeepAgentsPlugin``
    and its bound methods are registered on the worker.
    """

    def __init__(
        self,
        *,
        model_provider: Callable[[str], Any] | None = None,
        backends: Mapping[str, Callable[..., Any]] | None = None,
        callbacks: Sequence[CallbackFactory] = (),
        streaming_batch_interval: timedelta = timedelta(milliseconds=100),
        model_provider_in_thread: bool = False,
        backend_ops_in_thread: bool = False,
    ) -> None:
        """Store worker-side model and backend factories and streaming settings."""
        self._model_provider = model_provider or _default_model_provider
        self._model_provider_in_thread = model_provider_in_thread
        self._backend_ops_in_thread = backend_ops_in_thread
        self._backends = {
            name: _BackendFactory(name, factory)
            for name, factory in (backends or {}).items()
        }
        self._streaming_batch_interval = streaming_batch_interval
        self._callbacks = tuple(callbacks)

    async def _construct(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Build a model: on the loop by default, on a worker thread on opt-in.

        A synchronous provider may create an object bound to the running event
        loop (an ``aiohttp`` session), so it runs on the loop unless
        ``model_provider_in_thread`` is set. Awaitables are awaited either way.
        """
        if self._model_provider_in_thread:
            return await _call_backend(fn, *args)
        return await _call_on_loop(fn, *args)

    def _build_bound_model(self, input: ModelActivityInput) -> Any:
        model = self._model_provider(input.model_name)
        bind_kwargs = dict(input.bind_kwargs)
        if input.tool_schemas:
            tool_kwargs = {
                k: bind_kwargs.pop(k) for k in _TOOL_BIND_KWARGS if k in bind_kwargs
            }
            model = model.bind_tools(input.tool_schemas, **tool_kwargs)
        if bind_kwargs:
            model = model.bind(**bind_kwargs)
        return model

    async def _invoke_with_events(
        self, runnable: Runnable[Any, Any], value: Any, config: RunnableConfig
    ) -> Any:
        if not self._callbacks:
            return await runnable.ainvoke(value, config=config)

        from langchain_core.runnables.config import merge_configs

        from temporalio.deepagents._callbacks import activity_callbacks

        async with activity_callbacks(
            self._callbacks, self._streaming_batch_interval
        ) as (_, handlers):
            return await runnable.ainvoke(
                value, config=merge_configs(config, {"callbacks": handlers})
            )

    @activity.defn(name=GET_MODEL_PROFILE)
    @_auto_heartbeater
    async def get_model_profile(self, model_name: str) -> dict[str, Any] | None:
        """Return the LangChain profile of the model the provider builds for a name."""
        model = await self._construct(self._model_provider, model_name)
        profile = getattr(model, "profile", None)
        return dict(profile) if profile else None

    @activity.defn(name=INVOKE_MODEL)
    @_auto_heartbeater
    async def invoke_model(self, input: ModelActivityInput) -> ModelActivityOutput:
        """Run exactly one LLM call and return the resulting ``AIMessage``."""
        messages = _serde.load_messages(input.messages)
        config = _serde.rebuild_runnable_config(input.config)
        model = await self._construct(self._build_bound_model, input)
        try:
            message = await self._invoke_with_events(model, messages, config)
        except Exception as exc:
            overflow = _context_overflow_error(exc)
            if overflow is not None:
                raise overflow from exc
            translated = _translate_api_error(exc)
            if translated is not None:
                activity.logger.warning(
                    "Model call failed with an HTTP status error", exc_info=True
                )
                raise translated from exc
            raise
        return ModelActivityOutput(message=_serde.dump_object(message))

    @activity.defn(name=INVOKE_TOOL)
    @_auto_heartbeater
    async def invoke_tool(self, input: ToolActivityInput) -> ToolActivityOutput:
        """Execute one registered tool and return its ``ToolMessage``."""
        from temporalio.deepagents._tools import get_registered_tool

        tool = get_registered_tool(input.tool_name)
        if tool is None:
            raise ApplicationError(
                f"Tool {input.tool_name!r} is not registered on this worker. "
                "Call tool_as_activity(...) at startup on every activity worker, "
                "or expose a registered activity with activity_as_tool(...).",
                type="DeepAgentsUnknownTool",
                non_retryable=True,
            )
        config = _serde.rebuild_runnable_config(input.config)
        tool_call = {
            "name": input.tool_name,
            "args": _serde.load_tool_arg_messages(input.args, input.arg_messages),
            "id": input.tool_call_id,
            "type": "tool_call",
        }
        message = await self._invoke_with_events(tool, tool_call, config)
        return ToolActivityOutput(message=_serde.dump_object(message))

    @activity.defn(name=BACKEND_OP)
    @_auto_heartbeater
    async def backend_op(self, input: BackendOpInput) -> BackendOpOutput:
        """Run one operation against a factory-built or registered backend."""
        from temporalio.deepagents._tools import lookup_backend

        if input.backend_factory is not None:
            factory = self._backends.get(input.backend_factory)
            if factory is None:
                raise ApplicationError(
                    f"Backend factory {input.backend_factory!r} is not configured "
                    "on this worker. Configure DeepAgentsPlugin(backends=...) "
                    "on every activity worker.",
                    type="DeepAgentsUnknownBackendFactory",
                    non_retryable=True,
                )
            # An async factory runs on the loop, so it never waits for a free
            # executor thread; a sync one runs on a thread, as before.
            call = _call_on_loop if factory.is_async else _call_backend
            backend = await call(factory, input.factory_argument)
        else:
            backend = lookup_backend(input.backend_ref)
        if backend is None:
            raise ApplicationError(
                f"Backend {input.backend_ref!r} is not registered on this worker. "
                "Use TemporalBackend with a named worker-side factory for "
                "operations that may run in another process.",
                type="DeepAgentsUnknownBackend",
                non_retryable=True,
            )
        method = getattr(backend, input.op, None)
        if method is None:
            raise ApplicationError(
                f"Backend {input.backend_ref!r} has no operation {input.op!r}.",
                type="DeepAgentsUnknownBackendOp",
                non_retryable=True,
            )
        # A sync method runs on the event loop by default, because it may need
        # the running loop (to create an ``aiohttp`` session, say). With
        # ``backend_ops_in_thread`` it runs on a worker thread instead, so a
        # blocking call does not starve the heartbeat task; async methods run
        # on the loop either way.
        call = _call_backend if self._backend_ops_in_thread else _call_on_loop
        result = await call(
            method,
            *_serde.load_backend_result(input.args),
            **_serde.load_backend_result(input.kwargs),
        )
        # Protocol results are plain dataclasses whose attributes the
        # middleware reads in-workflow — tag them so the stub can rebuild
        # the real type instead of receiving a decayed dict.
        return BackendOpOutput(result=_serde.dump_backend_result(result))
