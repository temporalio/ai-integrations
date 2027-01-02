"""The tool + backend seams: the explicit per-unit Workflow-vs-Activity choice.

Deep Agents holds its tools and filesystem/shell backends in-workflow. A tool or
backend op that only reads and writes ``DeepAgentState`` is pure and belongs in
the workflow (deterministic, replay-safe). One that does real I/O — a web
search, a shell command, a disk write — must not run there. This module gives
the user three explicit ways to move that work to an activity:

* :func:`activity_as_tool` — expose an existing ``@activity.defn`` as a Deep
  Agents tool (Temporal adopters already have activities; don't make them
  re-declare);
* :func:`tool_as_activity` — wrap a LangChain ``BaseTool`` / callable so its
  execution runs as an activity;
* :class:`TemporalBackend` — wrap a real-I/O backend so each file/exec op runs
  as an activity.

An unwrapped non-builtin tool runs in-workflow. The plugin warns about one
passed in the ``tools=`` keyword of ``create_deep_agent``; it does not check
``tools`` passed by position or a sub-agent's tools.

Registries here live in a ``temporalio``-namespaced (sandbox-passthrough) module
and are process-local. Tools must be registered at startup in every activity
worker. Instance-backed ``TemporalBackend`` wrappers require activities to run
in the same process; named ``TemporalBackend`` handles send a factory argument
so any activity worker can construct the backend independently.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import sys
import threading
import typing
import uuid as _uuid
import warnings
import weakref
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import is_dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

if sys.version_info >= (3, 14):
    import annotationlib  # type: ignore[reportUnreachable]

from temporalio import activity as activity_mod
from temporalio import workflow
from temporalio.deepagents import _activity, _serde
from temporalio.workflow import ActivityConfig

# LangChain is a runtime dependency of the *tool seam*, but importing this module
# must not require it (the plugin imports it just to read tool defaults). So the
# ``langchain_core.tools`` symbols are imported lazily inside the functions that
# actually build tools; ``from __future__ import annotations`` keeps the type
# hints below as strings so they never touch LangChain at import time.
if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


# ---------------------------------------------------------------------------
# Tool registry (worker-side execution targets)
# ---------------------------------------------------------------------------

_TOOL_REGISTRY: dict[str, "BaseTool"] = {}
_BACKEND_REGISTRY: dict[str, Any] = {}
# Recently retired backends (insertion-ordered, oldest evicted first). Keeps a
# GC'd wrapper's backend reachable for the eviction -> activity-start window;
# see _unregister_backend. Bounded so retired backends cannot accumulate.
_RETIRED_BACKENDS: dict[str, Any] = {}
_RETIRED_BACKENDS_MAX = 512
# Serializes registration against the GC-time unregister in
# _unregister_backend, which may run on another thread.
_BACKEND_REGISTRY_LOCK = threading.Lock()

# Worker-wide default activity options for tools wrapped with tool_as_activity,
# set by the plugin. Not per-workflow state: fixed for the worker's lifetime, and
# this module is sandbox-passthrough so the workflow sees the configured value.
_tool_defaults: dict[str, Any] = {}

# The public arun entry point receives the model's call id and RunnableConfig;
# StructuredTool's coroutine receives only the validated tool arguments.
_tool_call_context: ContextVar[tuple[str | None, dict[str, Any]] | None] = ContextVar(
    "_temporal_deepagents_tool_call", default=None
)

_TOOL_CONTEXT_PATCH = "deepagents.wrapped-tool-call-context"


def set_tool_defaults(options: Any) -> None:
    """Install the plugin's default ``tool_activity_options`` (called by the plugin).

    Accepts a single ``ActivityConfig`` or a ``Mapping[tool_name, ActivityConfig]``.
    """
    _tool_defaults.clear()
    if options:
        _tool_defaults["__value__"] = options


def _resolve_tool_options(
    tool_name: str, instance_options: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Merge plugin tool defaults (possibly per-tool) with a per-call override."""
    opts: dict[str, Any] = {}
    default = _tool_defaults.get("__value__")
    if isinstance(default, Mapping):
        per_tool = default.get(tool_name)
        if isinstance(per_tool, Mapping):
            opts.update(per_tool)
        elif not any(isinstance(v, Mapping) for v in default.values()):
            opts.update(default)
    if instance_options:
        opts.update(instance_options)
    return opts


# Names of tools that route through Temporal (activity_as_tool / tool_as_activity),
# used to warn about unwrapped non-builtin tools at workflow build time.
_ROUTED_TOOL_NAMES: set[str] = set()

# Deep Agents' built-in tools run in-workflow (pure state mutations); they are
# not expected to be wrapped, so they never trigger the unwrapped-tool warning.
# These are the LLM-facing TOOL names (``read_file``, ``write_file``, …) —
# NOT the backend protocol method names in ``_BACKEND_OPS`` (``read``,
# ``aread``, …); the two namespaces intentionally differ.
_BUILTIN_TOOL_NAMES = frozenset(
    {
        "write_todos",
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "execute",
        "task",
    }
)


def register_tool(tool: BaseTool) -> None:
    """Record ``tool`` so :meth:`DeepAgentActivities.invoke_tool` can run it."""
    _TOOL_REGISTRY[tool.name] = tool


def warn_unwrapped_tools(tools: Any) -> None:
    """Warn once per unwrapped, non-builtin tool passed to ``create_deep_agent``.

    Running a tool in-workflow is only safe if it is pure/deterministic. The
    Workflow-vs-Activity choice must be conscious, so any user tool that was not
    routed through :func:`tool_as_activity` / :func:`activity_as_tool` gets a
    construction-time warning rather than silently executing in the workflow.
    """
    for tool in tools or ():
        name = getattr(tool, "name", getattr(tool, "__name__", None))
        if name is None or name in _BUILTIN_TOOL_NAMES or name in _ROUTED_TOOL_NAMES:
            continue
        warnings.warn(
            f"Tool {name!r} is passed to create_deep_agent unwrapped and will run "
            f"inside the workflow. That is only safe if it is pure/deterministic. "
            f"If it does I/O, wrap it with tool_as_activity(...) or expose an "
            f"existing activity with activity_as_tool(...).",
            stacklevel=3,
        )


def get_registered_tool(name: str) -> BaseTool | None:
    """Look up a tool registered by :func:`register_tool`."""
    return _TOOL_REGISTRY.get(name)


def register_backend(ref: str, backend: Any) -> None:
    """Record a backend so :meth:`DeepAgentActivities.backend_op` can reach it."""
    with _BACKEND_REGISTRY_LOCK:
        _BACKEND_REGISTRY[ref] = backend


def _unregister_backend(ref: str, inner: Any) -> None:
    """Retire ``ref`` from the registry if it still maps to ``inner``.

    GC hook for :class:`TemporalBackend` (via ``weakref.finalize``): a wrapper
    is typically constructed per workflow run, so without cleanup a long-lived
    worker accumulates one registry entry per run. The identity guard is
    load-bearing: refs are deterministic per run, so after a cache eviction a
    replay re-registers the *same* ref with a fresh inner backend — the evicted
    wrapper's finalizer must not remove that live registration.

    Retired entries move to the bounded :data:`_RETIRED_BACKENDS` store instead
    of vanishing: a ``backend_op`` activity scheduled just before a cache
    eviction can be delivered *after* the evicted wrapper is collected, and the
    replay that would re-register the ref only happens once that very activity
    completes. :func:`lookup_backend` still resolves the ref in that window.
    """
    with _BACKEND_REGISTRY_LOCK:
        if _BACKEND_REGISTRY.get(ref) is inner:
            del _BACKEND_REGISTRY[ref]
            _RETIRED_BACKENDS.pop(ref, None)
            _RETIRED_BACKENDS[ref] = inner
            while len(_RETIRED_BACKENDS) > _RETIRED_BACKENDS_MAX:
                _RETIRED_BACKENDS.pop(next(iter(_RETIRED_BACKENDS)))


def registered_backends() -> dict[str, Any]:
    """Return the live backend registry (read by the plugin at worker build)."""
    return _BACKEND_REGISTRY


def lookup_backend(ref: str) -> Any | None:
    """Resolve ``ref`` for a ``backend_op`` activity.

    Prefers the live registry, then falls back to recently retired entries so
    an activity dispatched before a cache eviction still resolves (see
    :func:`_unregister_backend`).
    """
    with _BACKEND_REGISTRY_LOCK:
        backend = _BACKEND_REGISTRY.get(ref)
        if backend is not None:
            return backend
        return _RETIRED_BACKENDS.get(ref)


# ---------------------------------------------------------------------------
# activity_as_tool
# ---------------------------------------------------------------------------


# Options activity_as_tool builds itself from the model's tool call.
_RESERVED_ACTIVITY_OPTIONS = frozenset({"arg", "args"})


def _call_function(method: Any) -> Callable | None:
    """Return the function under a function, staticmethod, classmethod or partialmethod."""
    while isinstance(method, (staticmethod, classmethod, functools.partialmethod)):
        method = (
            method.func
            if isinstance(method, functools.partialmethod)
            else method.__func__
        )
    return method if inspect.isfunction(method) else None


def _docstring(fn: Any) -> str | None:
    """Return ``fn``'s docstring, unless it is missing or blank."""
    doc = getattr(fn, "__doc__", None) if fn is not None else None
    return doc if doc and doc.strip() else None


def _generated_class_doc(cls: type) -> str | None:
    """Return the docstring dataclasses or namedtuple writes for a class that has none."""
    if is_dataclass(cls):
        try:
            # Format it as dataclasses did when it made the class.
            if sys.version_info >= (3, 14):
                signature = inspect.signature(  # type: ignore[reportUnreachable]
                    cls, annotation_format=annotationlib.Format.FORWARDREF
                )
                # 3.14 left a forward reference in the __init__ dataclasses
                # generated unevaluated, and the field keeps the reference from
                # that time.
                annotate = getattr(cls.__init__, "__annotate__", None)
                # Python 3.15 generates the docstring lazily from the current signature.
                if sys.version_info[:2] == (3, 14) and getattr(
                    annotate, "__generated_by_dataclasses__", False
                ):
                    field_types = {
                        n: f.type for n, f in cls.__dataclass_fields__.items()
                    }
                    signature = signature.replace(
                        parameters=[
                            p.replace(annotation=field_types.get(p.name, p.annotation))
                            for p in signature.parameters.values()
                        ]
                    )
            else:
                signature = inspect.signature(cls)  # type: ignore[reportUnreachable]
            return cls.__name__ + str(signature).replace(" -> None", "")
        except (TypeError, ValueError):
            return cls.__name__
    fields = getattr(cls, "_fields", None)
    if issubclass(cls, tuple) and isinstance(fields, tuple):
        names = ", ".join(fields) + ("," if len(fields) == 1 else "")
        return f"{cls.__name__}({names})"
    return None


def _class_doc(cls: type) -> str | None:
    """Return a class's own docstring, unless dataclasses or namedtuple wrote it."""
    doc = _docstring(cls)
    if doc is None or not doc.startswith(cls.__name__):
        return doc
    try:
        generated = _generated_class_doc(cls)
    except Exception:
        # dataclasses would have failed the same way, so it didn't write this
        # docstring.
        return doc
    return None if doc == generated else doc


def _tool_signature(
    activity: Callable,
) -> tuple[inspect.Signature, dict[str, Any], str | None, bool]:
    """Return the parameters the model fills, their types, and the tool's docstring.

    The signature keeps the activity's ``*args``, so LangChain builds the same
    schema for it as for the function itself. The fourth item is True when there
    is one.
    """
    if inspect.isclass(activity):
        # Workflow code references a callable-class activity by its class, but the
        # worker's registered instance runs __call__, so take __call__'s parameters
        # as an instance binds it: without the receiver of a method, classmethod or
        # partialmethod, and with every parameter of a staticmethod.
        calls = [vars(c)["__call__"] for c in activity.__mro__ if "__call__" in vars(c)]
        func = _call_function(calls[0]) if calls else None
        if func is None:
            raise ValueError(
                f"activity_as_tool requires {activity.__name__} to have a __call__ "
                "that is a function, staticmethod, classmethod or "
                "functools.partialmethod."
            )
        try:
            signature = inspect.signature(calls[0].__get__(object(), activity))
            hints = typing.get_type_hints(func, include_extras=True)
        except Exception as e:
            raise ValueError(
                f"activity_as_tool cannot read {activity.__name__}.__call__: {e}"
            ) from e
        # A functools.partialmethod that binds an argument by keyword makes the
        # arguments after it keyword-only.
        bound_by_keyword = isinstance(calls[0], functools.partialmethod) and bool(
            calls[0].keywords
        )
        # __call__'s own docstring, else the class's, else that of a __call__ it inherits.
        doc = (
            _docstring(_call_function(vars(activity).get("__call__")))
            or _class_doc(activity)
            or next(filter(None, map(_docstring, map(_call_function, calls))), None)
        )
    else:
        signature = inspect.signature(activity)
        hints = typing.get_type_hints(activity, include_extras=True)
        doc = activity.__doc__
        bound_by_keyword = False
        # A first parameter named `self` is the receiver of a method passed as
        # Class.method, however it is annotated: the worker registers the bound
        # method, so its instance supplies it.
        params = list(signature.parameters.values())
        if params and params[0].name == "self":
            signature = signature.replace(parameters=params[1:])
    # The tool passes the model's arguments to the activity by position, so it
    # can't pass keyword-only arguments or **kwargs. *args is offered as a list,
    # spread into the call. The model names every argument, positional-only ones
    # included.
    parameters = []
    star = False
    for p in signature.parameters.values():
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            star = True
        elif p.kind is inspect.Parameter.KEYWORD_ONLY:
            message = f"activity_as_tool cannot pass keyword-only argument {p.name!r}."
            if bound_by_keyword:
                message += (
                    " Its functools.partialmethod binds an argument by keyword,"
                    " which makes the arguments after it keyword-only."
                )
            raise ValueError(message)
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            raise ValueError(f"activity_as_tool cannot pass **{p.name}.")
        if p.kind is inspect.Parameter.POSITIONAL_ONLY:
            p = p.replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
        parameters.append(p)
    return signature.replace(parameters=parameters), hints, doc, star


def activity_as_tool(
    activity: Callable,
    *,
    name: str | None = None,
    description: str | None = None,
    activity_options: ActivityConfig | None = None,
) -> BaseTool:
    """Expose an existing Temporal activity as a Deep Agents tool.

    The returned tool advertises the activity's argument schema to the model and,
    when called in-workflow, dispatches to the activity via
    ``workflow.execute_activity`` — Temporal owns its retries and timeout.

    An activity's ``*args`` is offered as a list, spread into the call. The SDK
    reads no argument types for an activity with ``*args``, so the Worker decodes
    its arguments without them: a dataclass parameter arrives as a ``dict``.

    Args:
        activity: A function decorated with ``@activity.defn``, a method passed
            as ``Class.method``, or a callable-class activity passed as its class.
        name: Override the tool name advertised to the model (defaults to
            the activity definition name).
        description: Override the tool description advertised to the model
            (defaults to the activity docstring).
        activity_options: The ``workflow.execute_activity`` options for each
            call: timeouts, ``retry_policy``, ``task_queue``,
            ``heartbeat_timeout``, ``activity_id``, ``summary``, and so on. Must
            set ``start_to_close_timeout`` or ``schedule_to_close_timeout``.
            ``summary`` defaults to ``"tool:<name>"``. ``arg`` and ``args`` are
            reserved: the tool builds them from the model's call.

    Raises:
        ValueError: If ``activity`` is not a named activity, is an instance of a
            callable-class activity, is a class without a ``__call__`` the tool
            can use, or takes arguments the tool can't pass: keyword-only
            arguments or ``**kwargs``; if ``activity_options`` sets ``arg`` or
            ``args``; or if it sets neither a start-to-close nor a
            schedule-to-close timeout.
    """
    with workflow.unsafe.imports_passed_through():
        from langchain_core.tools import StructuredTool

    defn = activity_mod._Definition.from_callable(activity)
    if defn is None:
        raise ValueError(
            "activity_as_tool requires a function decorated with @activity.defn; "
            f"{getattr(activity, '__name__', activity)!r} is not an activity."
        )
    tool_name = name or defn.name
    if tool_name is None:
        raise ValueError(
            "activity_as_tool requires a named activity (dynamic activities "
            "have no definition name); pass name= explicitly."
        )
    if not inspect.isclass(activity) and hasattr(
        type(activity), "__temporal_activity_definition"
    ):
        raise ValueError(
            f"activity_as_tool requires the activity class {type(activity).__name__}, "
            "not an instance of it."
        )
    signature, hints, doc, star = _tool_signature(activity)
    tool_desc = description or (doc or f"Temporal activity {tool_name}.")

    opts: dict[str, Any] = dict(activity_options or {})
    reserved = _RESERVED_ACTIVITY_OPTIONS & opts.keys()
    if reserved:
        raise ValueError(
            f"activity_options must not set {', '.join(sorted(reserved))}: "
            "the tool builds the activity arguments from the model's call."
        )
    if (
        opts.get("start_to_close_timeout") is None
        and opts.get("schedule_to_close_timeout") is None
    ):
        raise ValueError(
            "activity_as_tool requires start_to_close_timeout or "
            "schedule_to_close_timeout in activity_options."
        )
    # The default summary this helper has always recorded.
    opts.setdefault("summary", f"tool:{tool_name}")
    # The model sends *args as a list under its own name, so the call binds it as
    # an ordinary parameter, None when the model leaves it out.
    call_signature = signature.replace(
        parameters=[
            p.replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None)
            if p.kind is inspect.Parameter.VAR_POSITIONAL
            else p
            for p in signature.parameters.values()
        ]
    )

    async def _run(*args: Any, **kwargs: Any) -> Any:
        # The model's arguments go to the activity by position, in parameter order.
        # Defaults are passed too: the worker decodes arguments with the
        # activity's type hints only when every parameter has a value.
        bound = call_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        activity_args = list(bound.args)
        if star:
            activity_args.extend(activity_args.pop() or ())
        return await workflow.execute_activity(activity, args=activity_args, **opts)

    # StructuredTool builds the model-facing schema from _run's signature and types.
    setattr(_run, "__signature__", signature)
    _run.__annotations__ = hints
    _run.__doc__ = doc

    _ROUTED_TOOL_NAMES.add(tool_name)
    return StructuredTool.from_function(
        coroutine=_run,
        name=tool_name,
        description=tool_desc,
    )


# ---------------------------------------------------------------------------
# tool_as_activity
# ---------------------------------------------------------------------------


def tool_as_activity(
    tool: BaseTool | Callable,
    *,
    start_to_close_timeout: timedelta,
    activity_options: Mapping[str, Any] | None = None,
) -> BaseTool:
    """Wrap a LangChain tool / callable so its execution runs as an activity.

    The underlying tool is registered on the worker; the returned tool keeps the
    same name and argument schema (so the model's calls are unchanged) but, when
    invoked in-workflow, dispatches ``deepagents.invoke_tool`` instead of running
    the tool body inline.

    Call this at the top level of the module that defines the tool, on every
    process that can execute tool activities, and import that module in the
    workflow file under ``workflow.unsafe.imports_passed_through()``. A tool
    defined in code the workflow sandbox loads (the workflow file, a module it
    imports without that guard, or the body of ``run``) is registered as the
    sandbox's copy, and the activity then runs that copy under the sandbox's
    restrictions. Registration inside a workflow alone does not make the tool
    available in another worker process.
    """
    with workflow.unsafe.imports_passed_through():
        from langchain_core.runnables.config import ensure_config
        from langchain_core.tools import BaseTool, StructuredTool

    base_tool: BaseTool
    if isinstance(tool, BaseTool):
        base_tool = tool
    else:
        base_tool = StructuredTool.from_function(
            tool if not _is_coroutine(tool) else None,
            coroutine=tool if _is_coroutine(tool) else None,
        )
    register_tool(base_tool)

    tool_name = base_tool.name
    opts = _resolve_tool_options(tool_name, activity_options)
    opts.setdefault("start_to_close_timeout", start_to_close_timeout)

    async def _run(**kwargs: Any) -> Any:
        from temporalio.deepagents.workflow import call_tool

        modern = workflow.patched(_TOOL_CONTEXT_PATCH)
        if modern and base_tool.return_direct:
            from temporalio.deepagents.workflow import DeepAgentsWorkflowError

            raise DeepAgentsWorkflowError(
                "tool_as_activity does not support return_direct=True. "
                "Return from the Workflow explicitly after calling the tool."
            )
        context = _tool_call_context.get() if modern else None
        call_id, config = context if context is not None else (None, {})
        fallback_id = kwargs.pop("__tool_call_id__", None)
        tool_call_id = (
            call_id if call_id is not None else fallback_id or workflow.uuid4().hex
        )
        activity_input = _activity.ToolActivityInput(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            args=kwargs,
            config=config,
        )
        output = await call_tool(
            activity_input,
            summary=f"tool:{tool_name}",
            **opts,
        )
        message = _serde.load_object(output.message)
        with workflow.unsafe.imports_passed_through():
            from langchain_core.messages import ToolMessage

        if isinstance(message, ToolMessage) and call_id is None:
            # Native calls with bare arguments return content, while calls
            # carrying a model's tool-call id return the complete ToolMessage.
            return message.content
        return message

    class ActivityTool(StructuredTool):
        """A native StructuredTool whose validated coroutine dispatches an Activity."""

        async def arun(
            self, tool_input: str | dict[str, Any], *args: Any, **kwargs: Any
        ) -> Any:
            """Retain the native validation and callback path around dispatch."""
            config = ensure_config(kwargs.get("config"))
            if kwargs.get("run_id") is not None:
                config["run_id"] = kwargs["run_id"]
            token = _tool_call_context.set(
                (
                    kwargs.get("tool_call_id"),
                    _serde.strip_runnable_config(config),
                )
            )
            try:
                return await super().arun(tool_input, *args, **kwargs)
            finally:
                _tool_call_context.reset(token)

    _ROUTED_TOOL_NAMES.add(tool_name)
    return ActivityTool(
        name=tool_name,
        description=base_tool.description,
        args_schema=base_tool.args_schema,  # type: ignore[arg-type]
        coroutine=_run,
    )


def _is_coroutine(fn: Any) -> bool:
    import inspect

    return inspect.iscoroutinefunction(fn)


# ---------------------------------------------------------------------------
# TemporalBackend
# ---------------------------------------------------------------------------

# Async protocol methods and their sync twins. deepagents' ``BackendProtocol``
# implements each async DEFAULT as ``asyncio.to_thread(sync_twin, ...)``; the
# deterministic workflow event loop has no thread executor, so any built-in
# tool call against an unwrapped in-workflow backend (e.g. the default
# ``StateBackend``) raises ``NotImplementedError``. A real model hits this on
# its first spontaneous ``grep``/``read_file`` call; scripted-model tests that
# never call built-ins sail past it.
_ASYNC_TO_SYNC_OPS: dict[str, str] = {
    "als": "ls",
    "als_info": "ls_info",
    "aread": "read",
    "awrite": "write",
    "aedit": "edit",
    "aglob": "glob",
    "aglob_info": "glob_info",
    "agrep": "grep",
    "agrep_raw": "grep_raw",
    "adownload_files": "download_files",
    "aupload_files": "upload_files",
    "aexecute": "execute",
    "adelete": "delete",
}

_original_backend_async_defaults: dict[str, Any] = {}


def install_backend_async_patch() -> None:
    """Make ``BackendProtocol``'s async defaults workflow-safe.

    Inside a workflow, run the sync twin inline: for state-only backends that
    is deterministic and semantically identical to the upstream default,
    which merely moves the same sync call onto a worker thread. Outside a
    workflow (activities, clients) the upstream default — thread hop plus
    timeout guard — is used unchanged. Subclasses that override an async
    method natively are unaffected; only the protocol defaults are replaced.
    Idempotent.
    """
    # Resolve the framework's top-level package explicitly.
    BackendProtocol = importlib.import_module(
        "deepagents.backends.protocol"
    ).BackendProtocol

    if _original_backend_async_defaults:
        return
    for async_name, sync_name in _ASYNC_TO_SYNC_OPS.items():
        original = BackendProtocol.__dict__.get(async_name)
        if original is None:
            continue

        def _make(sync_name: str, original: Any) -> Any:
            async def patched(self: Any, *args: Any, **kwargs: Any) -> Any:
                if workflow.in_workflow():
                    return getattr(self, sync_name)(*args, **kwargs)
                return await original(self, *args, **kwargs)

            return patched

        _original_backend_async_defaults[async_name] = original
        setattr(BackendProtocol, async_name, _make(sync_name, original))


def uninstall_backend_async_patch() -> None:
    """Restore ``BackendProtocol``'s upstream async defaults."""
    if not _original_backend_async_defaults:
        return
    BackendProtocol = importlib.import_module(
        "deepagents.backends.protocol"
    ).BackendProtocol

    for async_name, original in _original_backend_async_defaults.items():
        setattr(BackendProtocol, async_name, original)
    _original_backend_async_defaults.clear()


_original_tool_run: dict[str, Any] = {}
# Plugin run contexts that installed the patch and have not exited. Worker and
# Replayer lifetimes can overlap in one process, possibly on different threads,
# and the patch must stay until the last of them exits: Activity IDs depend on
# it. The lock makes each count change and its patch change one step.
_tool_call_scope_users = 0
_tool_call_scope_lock = threading.Lock()


def install_tool_call_scope_patch() -> None:
    """Run each tool under its tool call ID so nested Activities know their lane.

    Inside a workflow, ``BaseTool.run`` and ``BaseTool.arun`` run the tool in
    :func:`temporalio.deepagents.workflow.tool_call_scope`. This gives a
    sub-agent started by the ``task`` tool its parent tool call ID and a backend
    operation the ID of the file tool that requested it. Each call must be
    matched by one :func:`uninstall_tool_call_scope_patch`.
    """
    global _tool_call_scope_users
    with _tool_call_scope_lock:
        _tool_call_scope_users += 1
        if not _original_tool_run:
            _patch_tool_run()


def _patch_tool_run() -> None:
    """Wrap ``BaseTool.run`` and ``BaseTool.arun``; the caller holds the lock."""
    BaseTool = importlib.import_module("langchain_core.tools").BaseTool
    from temporalio.deepagents.workflow import tool_call_scope

    run, arun = BaseTool.run, BaseTool.arun

    def patched_run(
        self: Any, tool_input: Any, *args: Any, tool_call_id: Any = None, **kwargs: Any
    ) -> Any:
        if tool_call_id and workflow.in_workflow():
            with tool_call_scope(tool_call_id):
                return run(self, tool_input, *args, tool_call_id=tool_call_id, **kwargs)
        return run(self, tool_input, *args, tool_call_id=tool_call_id, **kwargs)

    async def patched_arun(
        self: Any, tool_input: Any, *args: Any, tool_call_id: Any = None, **kwargs: Any
    ) -> Any:
        if tool_call_id and workflow.in_workflow():
            with tool_call_scope(tool_call_id):
                return await arun(
                    self, tool_input, *args, tool_call_id=tool_call_id, **kwargs
                )
        return await arun(self, tool_input, *args, tool_call_id=tool_call_id, **kwargs)

    _original_tool_run.update(run=run, arun=arun)
    setattr(BaseTool, "run", patched_run)
    setattr(BaseTool, "arun", patched_arun)


def uninstall_tool_call_scope_patch() -> None:
    """Restore ``BaseTool.run`` and ``BaseTool.arun`` once no installer remains."""
    global _tool_call_scope_users
    with _tool_call_scope_lock:
        _tool_call_scope_users = max(_tool_call_scope_users - 1, 0)
        if _tool_call_scope_users or not _original_tool_run:
            return
        BaseTool = importlib.import_module("langchain_core.tools").BaseTool
        for name, original in _original_tool_run.items():
            setattr(BaseTool, name, original)
        _original_tool_run.clear()


# Backend METHOD names (deepagents ``BackendProtocol`` +
# ``SandboxBackendProtocol``) whose calls must cross the activity boundary:
# every sync I/O method, its async ``a``-prefixed twin, and the sandbox/shell
# execute pair. The async twins are load-bearing — deepagents' filesystem
# middleware drives backends through ``als``/``aread``/``awrite``/… — so
# intercepting only sync names lets an agent's built-in file tools run I/O
# in-workflow. These are backend PROTOCOL method names, distinct from the
# LLM-facing tool names in ``_BUILTIN_TOOL_NAMES`` (``read_file`` etc.).
_BACKEND_OPS = (
    # Sync protocol surface.
    "ls",
    "ls_info",
    "read",
    "write",
    "edit",
    "glob",
    "glob_info",
    "grep",
    "grep_raw",
    "download_files",
    "upload_files",
    "execute",
    "delete",
    # Async twins (what FilesystemMiddleware actually calls).
    "als",
    "als_info",
    "aread",
    "awrite",
    "aedit",
    "aglob",
    "aglob_info",
    "agrep",
    "agrep_raw",
    "adownload_files",
    "aupload_files",
    "aexecute",
    "adelete",
)

# Capability-gated ops. deepagents decides whether a backend has ``delete`` from
# the CLASS (``type(backend).delete`` against the protocol default) and whether
# it can ``execute`` from a nominal ``isinstance`` check against
# ``SandboxBackendProtocol`` (an ABC subclass, not a structural Protocol).
# Neither can be answered per instance, so the wrapper mirrors the inner
# backend at class level; see :func:`_wrapper_class_for`. Some probes read the
# method's SIGNATURE as well (``execute_accepts_timeout`` looks for a
# ``timeout`` parameter on ``type(backend).execute``), so these dispatchers
# also carry the inner method's signature; see :func:`_make_backend_op`.
_OPTIONAL_OPS = frozenset({"delete", "adelete", "execute", "aexecute"})


class TemporalBackend:
    """Route a real-I/O backend's operations through Temporal activities.

    Wrap a ``FilesystemBackend`` / ``LocalShellBackend`` / ``StoreBackend`` /
    ``CompositeBackend`` so each file or shell operation becomes a durable
    ``deepagents.backend_op`` activity instead of touching disk / shell from the
    workflow. State-only backends (``StateBackend``) need no wrapping — they are
    pure workflow state and run in-workflow.

    Unknown attribute access is forwarded to the inner backend so backend
    metadata / configuration the agent reads (but that does no I/O) still works.

    Wrapping an instance requires the operation's activity to run in the same
    process as the workflow. For multiple worker processes or serverless workers,
    pass the name of a factory registered with
    ``DeepAgentsPlugin(backends=...)`` instead. No backend is constructed
    in the workflow; each activity attempt invokes the worker-side factory.

    Args:
        inner: Backend instance, or the name of a worker-side backend factory.
        activity_options: SDK ``ActivityConfig`` for backend activity timeouts,
            retries and routing.
        factory_argument: Serializable argument passed to a named factory, such
            as a sandbox ID. It is recorded in workflow history; keep credentials
            on the worker. Factories declaring one positional parameter receive
            this value (``None`` by default); parameterless factories are called
            without arguments. Operations and retries must reconnect to the same
            external state; instance memory is not carried between operations.
        backend_type: Required for a named factory. Class used to advertise
            delete and shell capabilities and method signatures, without
            instantiating it. For a composite backend, supply a class exposing
            the default backend's capabilities.
        metadata: For a named factory, attributes read by workflow code, such
            as ``id`` for a sandbox. Values must be deterministic and require no I/O.
    """

    def __new__(
        cls,
        inner: Any,
        *,
        activity_options: ActivityConfig | None = None,
        factory_argument: Any = None,
        backend_type: type | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "TemporalBackend":
        """Pick the wrapper class that mirrors ``inner``'s optional capabilities.

        Applies to subclasses too: a user's ``class MyBackend(TemporalBackend)``
        gets a mirrored subclass of ``MyBackend``, so ``isinstance`` and any
        methods it defines are preserved.
        """
        if isinstance(inner, str):
            if not inner:
                raise ValueError("A backend factory name is required.")
            if backend_type is None:
                raise ValueError(
                    "backend_type is required for a named backend factory."
                )
            mirror = backend_type
        else:
            if (
                factory_argument is not None
                or backend_type is not None
                or metadata is not None
            ):
                raise ValueError(
                    "factory_argument, backend_type and metadata require a named backend factory."
                )
            mirror = inner
        target: type[TemporalBackend] = (
            cls
            if getattr(cls, "_temporal_mirror_of", None) is not None
            else _wrapper_class_for(mirror, cls)
        )
        return object.__new__(target)

    def __init__(
        self,
        inner: Any,
        *,
        activity_options: ActivityConfig | None = None,
        factory_argument: Any = None,
        backend_type: type | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Wrap an instance or reference a named worker-side backend factory."""
        self._backend_factory: str | None = None
        self._factory_argument: Any = None
        self._configure_dispatch(activity_options)
        if isinstance(inner, str):
            self._inner = SimpleNamespace(**dict(metadata or {}))
            self._backend_factory = inner
            self._factory_argument = factory_argument
            return
        self._inner = inner
        register_backend(self._ref, inner)
        # Balance the registration when this wrapper is garbage-collected
        # (workflow completion / cache eviction) so per-run backends do not
        # accumulate in the worker-global registry. The finalizer captures
        # (ref, inner) — not ``self`` — so it cannot keep the wrapper alive,
        # and it only removes its own registration (see _unregister_backend).
        self._finalizer = weakref.finalize(self, _unregister_backend, self._ref, inner)

    def _configure_dispatch(self, activity_options: ActivityConfig | None) -> None:
        # A deterministic id: workflow.uuid4() is seeded per-run, so the ref is
        # identical across replays (unlike id(inner)). Falls back to a plain uuid
        # when a backend is wrapped outside a workflow (e.g. in a plain test).
        if workflow.in_workflow():
            self._ref = f"backend:{workflow.uuid4().hex}"
        else:
            self._ref = f"backend:{_uuid.uuid4().hex}"
        self._opts: dict[str, Any] = dict(activity_options or {})
        self._opts.setdefault("start_to_close_timeout", timedelta(minutes=1))

    async def _dispatch(self, op: str, *args: Any, **kwargs: Any) -> Any:
        from temporalio.deepagents.workflow import call_backend_op

        activity_input = _activity.BackendOpInput(
            backend_ref=self._ref,
            op=op,
            args=_serde.dump_backend_result(list(args)),
            kwargs=_serde.dump_backend_result(dict(kwargs)),
            backend_factory=self._backend_factory,
            factory_argument=self._factory_argument,
        )
        output = await call_backend_op(
            activity_input,
            summary=f"backend:{op}",
            **self._opts,
        )
        return _serde.load_backend_result(output.result)

    def __getattr__(self, name: str) -> Any:
        """Forward anything that is not an I/O op to the inner backend unchanged."""
        return getattr(self._inner, name)


def _make_backend_op(name: str, mirror: Any = None) -> Callable[..., Any]:
    """Build the activity dispatcher for backend op ``name``.

    ``mirror`` is the inner backend's own method for the op. When given, the
    dispatcher advertises that method's signature (through ``__signature__``;
    it still accepts and forwards any arguments). deepagents probes some
    capabilities by signature: ``execute_accepts_timeout`` looks for a
    ``timeout`` parameter on ``type(backend).execute`` and, unlike the
    ``max_count`` probe, does not take ``**kwargs`` as a stand-in, so a bare
    ``(*args, **kwargs)`` dispatcher made a wrapped ``LocalShellBackend``
    refuse the per-command ``timeout`` its unwrapped self accepts. Carrying the
    inner signature keeps every such probe answering exactly as it does for the
    inner backend, including for a sandbox that does *not* accept ``timeout``
    (deepagents then declines the call up front instead of the activity failing
    on an unexpected keyword).
    """

    async def _op(self: TemporalBackend, *args: Any, **kwargs: Any) -> Any:
        return await self._dispatch(name, *args, **kwargs)

    _op.__name__ = _op.__qualname__ = name
    if mirror is not None:
        try:
            signature = inspect.signature(mirror)
        except (TypeError, ValueError):
            pass
        else:
            setattr(_op, "__signature__", signature)
    return _op


# The I/O ops are real class-level methods, not ``__getattr__`` products, so
# class-based capability checks in deepagents see them.
for _op_name in _BACKEND_OPS:
    if _op_name not in _OPTIONAL_OPS:
        setattr(TemporalBackend, _op_name, _make_backend_op(_op_name))

_wrapper_classes: dict[tuple[type, type, bool, bool], type[TemporalBackend]] = {}


def _wrapper_class_for(
    inner: Any, base: type[TemporalBackend]
) -> type[TemporalBackend]:
    """Return the subclass of ``base`` whose optional capabilities mirror ``inner``.

    ``delete`` / ``adelete``: a delete-capable inner backend gets dispatchers
    like every other op; any other inner backend keeps the protocol defaults,
    so deepagents disables its delete tool exactly as it would for the
    unwrapped backend. Execution: deepagents offers its shell tool only to a
    nominal ``SandboxBackendProtocol`` instance, so when deepagents reports the
    inner backend as execution-capable the mirror also derives from that class
    (with ``execute`` / ``aexecute`` dispatchers and ``id`` forwarded); a wrapper
    around a plain filesystem or store backend stays a non-sandbox class. The
    dispatchers built here carry the inner methods' signatures, which deepagents
    reads for finer probes such as ``execute_accepts_timeout``; see
    :func:`_make_backend_op`. An op that ``base`` already defines (a user
    subclass) is left alone. Without deepagents installed there is nothing to
    mirror and ``base`` is used as-is.
    """
    try:
        protocol = importlib.import_module("deepagents.backends.protocol")
        filesystem = importlib.import_module("deepagents.middleware.filesystem")
    except ImportError:
        return base
    inner_cls = inner if isinstance(inner, type) else type(inner)
    default_delete = protocol.BackendProtocol.delete
    has_delete = getattr(inner_cls, "delete", default_delete) is not default_delete
    has_execute = (
        issubclass(inner_cls, protocol.SandboxBackendProtocol)
        if isinstance(inner, type)
        else bool(filesystem.supports_execution(inner))
    )
    # Keyed by the inner CLASS too, since the dispatchers carry its method
    # signatures. ``has_execute`` stays in the key: for a ``CompositeBackend``
    # deepagents answers it per instance, from the default backend.
    key = (base, inner_cls, has_delete, has_execute)
    cls = _wrapper_classes.get(key)
    if cls is None:
        namespace: dict[str, Any] = {
            "__module__": base.__module__,
            "__qualname__": base.__qualname__,
            "__doc__": base.__doc__,
            "_temporal_mirror_of": base,
        }
        for op in ("delete", "adelete"):
            if hasattr(base, op):
                continue
            namespace[op] = (
                _make_backend_op(op, mirror=getattr(inner_cls, op, None))
                if has_delete
                else getattr(protocol.BackendProtocol, op)
            )
        bases: tuple[type, ...] = (base,)
        if has_execute:
            sandbox_cls = protocol.SandboxBackendProtocol
            if not issubclass(base, sandbox_cls):
                bases = (base, sandbox_cls)
            for op in ("execute", "aexecute"):
                if not hasattr(base, op):
                    namespace[op] = _make_backend_op(
                        op, mirror=getattr(inner_cls, op, None)
                    )
            if not hasattr(base, "id"):
                # The sandbox class defines ``id``; keep reading the inner
                # backend's, which ``__getattr__`` would otherwise have served.
                namespace["id"] = property(lambda self: self._inner.id)
        # Workflow tasks run on a thread pool, so two runs can build the same
        # key at once; the first class stored wins for both callers.
        cls = _wrapper_classes.setdefault(key, type(base.__name__, bases, namespace))
    return cls
