"""Refuse Locus's ``ExternalHooks`` inside the workflow.

``ExternalHooks`` runs an operator's shell commands and HTTP calls at the
agent's lifecycle points. Workflow code can do neither, and a command that did
run would run again on every replay. The run fails when it starts instead.
"""

from __future__ import annotations

import functools
import threading
from typing import Any

from locus.hooks.external import ExternalHooks
from temporalio import workflow
from temporalio.exceptions import ApplicationError

_lock = threading.Lock()
_installed = False


def _refuse_in_workflow() -> None:
    if workflow.in_workflow() and not workflow.unsafe.is_sandbox_unrestricted():
        raise ApplicationError(
            "ExternalHooks runs shell commands and HTTP calls, which Workflow code "
            "cannot do. Remove it from the agent's hooks, and do that work in an "
            "Activity or in a HookProvider that is deterministic.",
            type="LocusExternalHooks",
            non_retryable=True,
        )


def refuse_external_hooks_in_workflows() -> None:
    """Make ``ExternalHooks`` fail the run in workflow code. Idempotent."""
    global _installed
    with _lock:
        if _installed:
            return
        before_invocation = ExternalHooks.on_before_invocation
        run = ExternalHooks.run
        arun = ExternalHooks.arun

        # Every run starts here, whichever events have hooks configured.
        @functools.wraps(before_invocation)
        async def refusing_before_invocation(
            self: ExternalHooks, *args: Any, **kwargs: Any
        ) -> Any:
            _refuse_in_workflow()
            return await before_invocation(self, *args, **kwargs)

        # The two ways a hook is executed, for callers that skip the lifecycle.
        @functools.wraps(run)
        def refusing_run(self: ExternalHooks, *args: Any, **kwargs: Any) -> Any:
            _refuse_in_workflow()
            return run(self, *args, **kwargs)

        @functools.wraps(arun)
        async def refusing_arun(self: ExternalHooks, *args: Any, **kwargs: Any) -> Any:
            _refuse_in_workflow()
            return await arun(self, *args, **kwargs)

        ExternalHooks.on_before_invocation = refusing_before_invocation  # type: ignore[method-assign]
        ExternalHooks.run = refusing_run  # type: ignore[method-assign]
        ExternalHooks.arun = refusing_arun  # type: ignore[method-assign]
        _installed = True
