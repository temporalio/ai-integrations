"""Workflow-side wrappers for executing LangGraph nodes inline in a workflow."""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import dataclasses
import functools
import weakref
from collections.abc import Awaitable
from inspect import iscoroutinefunction
from typing import Any, Callable

from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph._internal._constants import CONFIG_KEY_RUNTIME
from langgraph._internal._runnable import RunnableCallable
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from temporalio import workflow
from temporalio.contrib.workflow_streams._stream import _PUBLISH_SIGNAL
from temporalio.langgraph._langgraph_config import refuse_idle_timeout
from temporalio.langgraph._task_cache import (
    NO_CHECKPOINTER,
    call_scope,
    graph_run,
    invocation_scope,
)


def wrap_workflow(
    name: str,
    func: Callable[..., Any],
    *,
    injected: frozenset[str] = frozenset(),
    streaming_topic: str | None = None,
    summary_fn: Callable[[tuple[Any, ...], dict[str, Any]], str | None] | None = None,
) -> Callable[..., Awaitable[Any]]:
    """Wrap a function as a workflow-side LangGraph node.

    Mirrors :func:`wrap_activity`: the outer wrapper resolves a stream
    writer and passes it to an inner ``run`` that invokes the user
    function with the writer installed. Workflow-side nodes publish
    synchronously to the in-workflow ``WorkflowStream`` (no signal
    round-trip); activity-side nodes go through ``WorkflowStreamClient``.

    Workflow-side nodes have no activity to carry a summary, so a
    ``summary_fn`` result updates the workflow's current details via
    :func:`temporalio.workflow.set_current_details` (last-writer-wins);
    an empty result clears it.

    The calls it makes are counted per call of ``name`` with its input (see
    :func:`call_scope`): its arguments, without the keyword arguments named
    in ``injected``, which LangGraph passes to a node.
    """

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        refuse_idle_timeout()

        if summary_fn is not None:
            # Always write (clearing when empty) so this node never shows a
            # stale summary left by an earlier workflow-bound node.
            workflow.set_current_details(summary_fn(args, kwargs) or "")

        async def run(stream_writer: Callable[[Any], None] | None) -> Any:
            token = None
            if stream_writer is not None:
                config = var_child_runnable_config.get() or {}
                configurable = dict(config.get("configurable") or {})
                runtime = configurable.get(CONFIG_KEY_RUNTIME)
                if runtime is not None:
                    configurable[CONFIG_KEY_RUNTIME] = dataclasses.replace(
                        runtime, stream_writer=stream_writer
                    )
                    token = var_child_runnable_config.set(
                        {**config, "configurable": configurable}
                    )
            caller = {k: v for k, v in kwargs.items() if k not in injected}
            try:
                with call_scope(name, args, caller):
                    if iscoroutinefunction(func):
                        return await func(*args, **kwargs)
                    return func(*args, **kwargs)
            finally:
                if token is not None:
                    var_child_runnable_config.reset(token)

        if streaming_topic is None:
            return await run(stream_writer=None)
        publish_handler = workflow.get_signal_handler(_PUBLISH_SIGNAL)
        stream = getattr(publish_handler, "__self__")
        topic = stream.topic(streaming_topic)
        return await run(stream_writer=topic.publish)

    return wrapper


def scope_router(name: str, path: Runnable[Any, Any]) -> Runnable[Any, Any]:
    """Wrap a conditional edge's router so its calls are counted per router call.

    LangGraph runs a router in its source node's task once the node
    finishes, so the routers of parallel nodes would otherwise make their
    calls in the order the nodes finish, which changes after continue-as-new
    when the nodes' results come from the cache. Like a workflow-side node,
    a router counts its calls per call of ``name`` with its input (see
    :func:`call_scope`). The routers of the tasks that ``Send`` makes for
    one node are told apart by their input, not by the order of the
    packets, which can change after continue-as-new; routers with the same
    input are told apart by the order they run in, and make the same calls.
    A router that this function wrapped is wrapped again from the original
    under ``name``, so the router has one wrapper, named by the last
    registration, and :func:`graph` binds it to the name it is retrieved by.
    """
    path = _unscoped.get(path, path) if isinstance(path, RunnableCallable) else path

    async def aroute(value: Any, config: RunnableConfig) -> Any:
        with call_scope(name, (value,)):
            return await path.ainvoke(value, config)

    def route(value: Any, config: RunnableConfig) -> Any:
        with call_scope(name, (value,)):
            return path.invoke(value, config)

    scoped = RunnableCallable(
        route, aroute, name=path.get_name(), trace=False, recurse=False
    )
    _unscoped[scoped] = path
    return scoped


# The routers that scope_router() has made, each with the router it wraps.
_unscoped: weakref.WeakKeyDictionary[RunnableCallable, Runnable[Any, Any]] = (
    weakref.WeakKeyDictionary()
)
# The entrypoint functions that track_invocations() has wrapped.
_tracked: weakref.WeakSet[RunnableCallable] = weakref.WeakSet()


def track_invocations(runnable: RunnableCallable) -> None:
    """Run an entrypoint's function in an invocation scope, in place.

    Each invocation then tracks its calls (see :func:`invocation_scope`).
    Its input is the positional argument; LangGraph injects the keyword
    arguments. Wraps a function once, however many plugins are built with it.
    """
    if runnable in _tracked:
        return
    name, func, afunc = runnable.get_name(), runnable.func, runnable.afunc
    if func is not None:

        def tracked(*args: Any, **kwargs: Any) -> Any:
            with invocation_scope(name, args):
                return func(*args, **kwargs)

        runnable.func = tracked
    if afunc is not None:

        async def atracked(*args: Any, **kwargs: Any) -> Any:
            with invocation_scope(name, args):
                return await afunc(*args, **kwargs)

        runnable.afunc = atracked
    _tracked.add(runnable)


def key_runs(builder: StateGraph[Any, Any, Any, Any], name: str) -> None:
    """Count the calls of each run of a graph that ``builder`` compiles by its input.

    A run started with ``invoke()`` or ``ainvoke()`` of the compiled graph
    from a node, task or entrypoint gets its key from ``name`` and its input
    (see :func:`graph_run`).
    """
    compile_graph = builder.compile

    @functools.wraps(compile_graph)
    def compile_keyed(
        *args: Any, **kwargs: Any
    ) -> CompiledStateGraph[Any, Any, Any, Any]:
        compiled = compile_graph(*args, **kwargs)
        invoke, ainvoke = compiled.invoke, compiled.ainvoke

        def keyed_invoke(input: Any, *rest: Any, **options: Any) -> Any:
            with graph_run(name, input):
                return invoke(input, *rest, **options)

        async def keyed_ainvoke(input: Any, *rest: Any, **options: Any) -> Any:
            with graph_run(name, input):
                return await ainvoke(input, *rest, **options)

        setattr(compiled, "invoke", keyed_invoke)
        setattr(compiled, "ainvoke", keyed_ainvoke)
        return compiled

    setattr(builder, "compile", compile_keyed)


def track_reruns(builder: StateGraph[Any, Any, Any, Any]) -> None:
    """Mark the runs of a graph that ``builder`` compiles with ``checkpointer=False``.

    LangGraph runs such a graph again from its start when it resumes the
    node or task that ran it, so it restores none of the calls made in the
    graph. The mark goes into the compiled graph's config, which LangGraph
    gives to every run of the graph and to its nodes, so each call made in
    a run is noted as one that LangGraph makes again (see
    :func:`call_scope`). A graph that inherits the checkpointer of the graph
    that runs it is resumed from its checkpoint, and is not marked.
    """
    compile_graph = builder.compile

    @functools.wraps(compile_graph)
    def compile_marked(
        *args: Any, **kwargs: Any
    ) -> CompiledStateGraph[Any, Any, Any, Any]:
        compiled = compile_graph(*args, **kwargs)
        if compiled.checkpointer is False:
            return compiled.with_config(configurable={NO_CHECKPOINTER: True})
        return compiled

    setattr(builder, "compile", compile_marked)
