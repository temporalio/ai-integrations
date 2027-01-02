"""Run LangChain's sync calls directly in the workflow.

LangChain runs a sync tool, output parser, ``RunnableLambda`` or LangGraph step
from async code with its ``run_in_executor`` helper, which runs it on a thread.
The workflow event loop has no threads, so the call raises
``NotImplementedError``. The modules that make those calls import the helper by
name and pass through the workflow sandbox, so the plugin rebinds that name to
a stand-in that runs the call inline in a workflow and calls the helper
everywhere else. The helper's other callers, such as caches, retrievers, vector
stores and ``ShellToolMiddleware``, do I/O and fail as before.

LangGraph stores the helper in each sync step when it builds a graph, so a
graph built before the Worker or Replayer keeps it. Workflow code is imported
again in the sandbox for each run, so its graphs get the stand-in. LangGraph's
refusal of a timeout on a sync step recognizes both.

LangChain runs a graph step with several nodes, ``batch`` and
``RunnableParallel`` on its own thread pool, whose threads run outside the
Workflow. The plugin swaps that pool's class for one that refuses work in
Workflow code, so those calls fail the Workflow Task before anything runs on a
thread. A graph whose steps each run one node never uses the pool.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import inspect
import threading
from collections.abc import Callable
from functools import partial
from typing import Any

from temporalio import workflow
from temporalio.worker import (
    ExecuteWorkflowInput,
    Interceptor,
    WorkflowInboundInterceptor,
    WorkflowInterceptorClassInput,
)
from temporalio.worker.workflow_sandbox import RestrictedWorkflowAccessError

# The modules whose ``run_in_executor`` runs a tool, an output parser, a
# runnable with only a sync invoke, or a LangGraph step.
_MODULES = (
    "langchain_core.tools.base",
    "langchain_core.tools.simple",
    "langchain_core.tools.structured",
    "langchain_core.output_parsers.base",
    "langchain_core.output_parsers.transform",
    "langchain_core.runnables.base",
    "langgraph._internal._runnable",
    "langgraph.pregel._call",
)

# From LangGraph 1.2.0, this module compares a sync step's function with the
# helper, to refuse a timeout on that step. Steps built before the swap hold
# the helper and later ones the stand-in, so the plugin wraps the check.
_TIMEOUT_CHECK = "langgraph.pregel._utils"
_EXECUTOR_CHECK = "_is_executor_backed_afunc"

# Runs recorded before this change keep their old path: sync calls fail as
# before, and the thread pool stays open to them.
_PATCH = "deepagents-sync-calls-inline"

# Sentinel marking a workflow loop whose same-thread call_soon_threadsafe and
# is_closed shims are already installed, so multiple plugins do not double-wrap.
_WORKFLOW_THREAD_CALLBACKS = "_temporal_workflow_thread_callbacks"

_POOL_MESSAGE = (
    "LangChain tried to run work on its thread pool in a Workflow, for example a "
    "LangGraph step with several nodes, batch() or RunnableParallel. Those threads "
    "run outside the Workflow. Use the async form, such as await graph.ainvoke(...), "
    "or move the call into an Activity."
)


class WorkflowLoopInterceptor(Interceptor):
    """Interceptor that enables same-thread callbacks on the workflow loop."""

    def workflow_interceptor_class(
        self, input: WorkflowInterceptorClassInput
    ) -> type[WorkflowInboundInterceptor]:
        """Return the inbound interceptor that configures the workflow loop."""

        class Inbound(WorkflowInboundInterceptor):
            async def execute_workflow(self, input: ExecuteWorkflowInput) -> Any:
                _support_workflow_thread_callbacks(asyncio.get_running_loop())
                return await self.next.execute_workflow(input)

        return Inbound


def _support_workflow_thread_callbacks(loop: asyncio.AbstractEventLoop) -> None:
    """Run same-thread ``call_soon_threadsafe`` via ``call_soon`` and report open.

    LangChain's ``astream_events`` memory stream and LangGraph's
    ``stream_mode="messages"`` bridge schedule callbacks with
    ``loop.call_soon_threadsafe`` and check ``loop.is_closed`` on errors. The
    workflow event loop leaves both unimplemented. Calls made from the workflow
    thread run through ``loop.call_soon``; calls from any other thread (or when
    the workflow has no active thread) still delegate to the loop's original
    implementation. ``is_closed`` reports ``True`` once the workflow instance
    begins eviction.
    """
    if getattr(loop, _WORKFLOW_THREAD_CALLBACKS, False):
        return
    get_thread_id = getattr(loop, "get_thread_id", None)
    if not callable(get_thread_id):
        return
    orig_call_soon_threadsafe = loop.call_soon_threadsafe
    orig_is_closed = loop.is_closed

    def call_soon_threadsafe(
        callback: Callable[..., Any],
        *args: Any,
        context: contextvars.Context | None = None,
    ) -> asyncio.Handle:
        if get_thread_id() != threading.get_ident():
            return orig_call_soon_threadsafe(callback, *args, context=context)
        return loop.call_soon(callback, *args, context=context)

    def is_closed() -> bool:
        try:
            return orig_is_closed()
        except NotImplementedError:
            return bool(getattr(loop, "_deleting", False))

    setattr(loop, "call_soon_threadsafe", call_soon_threadsafe)
    setattr(loop, "is_closed", is_closed)
    setattr(loop, _WORKFLOW_THREAD_CALLBACKS, True)


def _refuse_in_workflows(pool: type) -> type:
    class WorkflowPool(pool):  # type: ignore[valid-type, misc]
        refuses_workflow_work = True

        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            if (
                workflow.patched(_PATCH)
                if workflow.in_workflow()
                else workflow.unsafe.in_sandbox()
            ):
                raise RestrictedWorkflowAccessError(
                    "langchain_core.runnables.config.ContextThreadPoolExecutor",
                    override_message=_POOL_MESSAGE,
                )
            return super().submit(fn, *args, **kwargs)

    return WorkflowPool


async def _run_in_executor(
    executor_or_config: Any, func: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    if not workflow.in_workflow() or not workflow.patched(_PATCH):
        from langchain_core.runnables.config import run_in_executor

        return await run_in_executor(executor_or_config, func, *args, **kwargs)
    try:
        # Like the helper, run it in a copy of the current context.
        return contextvars.copy_context().run(func, *args, **kwargs)
    except StopIteration as exc:
        raise RuntimeError from exc


def _recognize_stand_in(check: Callable[..., Any], helper: Any) -> Any:
    def is_executor_backed(afunc: Any) -> bool:
        if isinstance(afunc, partial) and afunc.func is _run_in_executor:
            afunc = partial(helper, *afunc.args, **afunc.keywords)
        return bool(check(afunc))

    is_executor_backed.recognizes_stand_in = True  # type: ignore[attr-defined]
    return is_executor_backed


_install_lock = threading.Lock()


def run_sync_calls_in_workflows() -> None:
    """Rebind the helper in ``_MODULES`` for both Workers and Replayers."""
    from langchain_core.runnables import config
    from langchain_core.runnables.config import run_in_executor

    with _install_lock:
        modules = [importlib.import_module(name) for name in _MODULES]
        for module in modules:
            current = getattr(module, "run_in_executor", None)
            if current is not run_in_executor and current is not _run_in_executor:
                raise RuntimeError(
                    f"Unsupported LangChain run_in_executor in {module.__name__}; "
                    "the Deep Agents plugin requires the helper imported by name "
                    "to run sync tools in the workflow."
                )
        factory = inspect.unwrap(config.get_executor_for_config)
        if "ContextThreadPoolExecutor" not in factory.__code__.co_names:
            raise RuntimeError(
                "Unsupported langchain_core.runnables.config.get_executor_for_config; "
                "the Deep Agents plugin requires it to build ContextThreadPoolExecutor."
            )
        utils = importlib.import_module(_TIMEOUT_CHECK)
        check = None
        if getattr(utils, "run_in_executor", None) is run_in_executor:
            check = getattr(utils, _EXECUTOR_CHECK, None)
            if not callable(check):
                raise RuntimeError(
                    f"Unsupported LangGraph timeout check in {_TIMEOUT_CHECK}; "
                    "the Deep Agents plugin requires its "
                    f"{_EXECUTOR_CHECK} to keep refusing timeouts on sync steps."
                )
        for module in modules:
            setattr(module, "run_in_executor", _run_in_executor)
        pool = config.ContextThreadPoolExecutor
        if not getattr(pool, "refuses_workflow_work", False):
            setattr(config, "ContextThreadPoolExecutor", _refuse_in_workflows(pool))
        if check is not None and not getattr(check, "recognizes_stand_in", False):
            wrapped = _recognize_stand_in(check, run_in_executor)
            setattr(utils, _EXECUTOR_CHECK, wrapped)
