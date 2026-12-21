"""Per-call tool approval for ``create_temporal_deep_agent(approval_handler=...)``.

``interrupt_on=`` pauses the whole graph: LangGraph raises the interrupt at the
end of the step, so when a sub-agent asks for approval while sibling sub-agents
run in the same step (parallel ``task`` calls), nothing is pending until the
slowest sibling finishes, and the resume waits for every decision.

With an ``approval_handler``, ``interrupt_on`` stays the approval policy and
Deep Agents still builds its ``HumanInTheLoopMiddleware`` for the main agent and
every declarative sub-agent. When such an agent is compiled, the native
middleware is split in two, both reusing its own configuration and helpers:

- :class:`_ApprovalPolicy` takes its place in the stack. Its after-model hook
  runs where the native one runs and evaluates ``when`` and ``description``
  exactly as it does, but instead of interrupting it records in graph state
  the request for each call that needs a decision. Its tool wrapper applies an
  edit where the native one applies it.
- :class:`_ApprovalGate` goes first in the stack, so it wraps every other tool
  middleware. For a call the policy marked, it awaits the handler with that
  request and decides the call before any other middleware can run, retry or
  skip the tool.

Deep Agents compiles a declarative sub-agent again when a task call carries a
response schema in its config, after ``create_temporal_deep_agent`` has
returned. A ``task`` tool built for an agent with a handler therefore puts that
one compilation back in the handler's scope; what the sub-agent then runs,
including an agent one of its tools builds, keeps its own setting.
"""

from __future__ import annotations

import contextvars
import importlib
import inspect
import json
from collections import Counter
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
    from langchain.agents.middleware.human_in_the_loop import HITLRequest
    from langchain.agents.middleware.types import AgentState, PrivateStateAttr
    from langchain.agents.structured_output import (
        AutoStrategy,
        ProviderStrategy,
        ToolStrategy,
    )
    from langchain_core.messages import AIMessage, ToolMessage
    from langgraph.runtime import get_runtime

    from deepagents.middleware.subagents import (
        SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY,
        SubAgentMiddleware,
    )

if TYPE_CHECKING:
    from langchain.agents.middleware.human_in_the_loop import HITLResponse

ApprovalHandler = Callable[[str, "HITLRequest"], Awaitable["HITLResponse"]]
"""``approval_handler(request_id, request) -> response``.

``request`` is a native ``HITLRequest`` with one action; the response is a
native ``HITLResponse`` with one decision.
"""

# Deep Agents modules whose create_agent compiles agents with interrupt_on.
_AGENT_BUILDERS = ("deepagents.graph", "deepagents.middleware.subagents")
# The Deep Agents function that builds the ``task`` tool, which compiles a
# sub-agent again with ``_SUBAGENT_BUILDER`` when a task call carries a
# response schema.
_TASK_TOOL_MODULE = "deepagents.middleware.subagents"
_TASK_TOOL_BUILDER = "_build_task_tool"
_SUBAGENT_BUILDER = "create_sub_agent"
# HumanInTheLoopMiddleware helpers reused so that `when`, the request and the
# decision behave exactly as with the native middleware.
_NATIVE_HELPERS = (
    "_should_interrupt",
    "_create_action_and_config",
    "_process_decision",
    "_apply_edit",
    "_annotate_edited_result",
)
_PATCHED = "_temporal_approval_patch"
_REQUIRED_KEY = "temporal_approval_required"


# Set while an agent with a handler is compiled; None while one without is.
_scope_var: contextvars.ContextVar[_ApprovalScope | None] = contextvars.ContextVar(
    "temporal_deepagents_approval_scope", default=None
)
# Set by the gate while an edited call runs: (policy, call id, reviewer's action).
_edit_var: contextvars.ContextVar[tuple[Any, Any, Any] | None] = contextvars.ContextVar(
    "temporal_deepagents_approval_edit", default=None
)
# Set while a task tool with a response schema runs: the scope of its one
# run-time compilation.
_compile_var: contextvars.ContextVar[_PendingCompile | None] = contextvars.ContextVar(
    "temporal_deepagents_compile_scope", default=None
)


class _ApprovalScope:
    """The handler and the request ids of one ``create_temporal_deep_agent`` call."""

    def __init__(self, handler: ApprovalHandler) -> None:
        self.handler = handler
        self._unnamed = 0
        # Every request id handed out, pending or decided, so a decision can
        # only ever match the action the reviewer saw.
        self._issued: set[str] = set()

    def request_id(self, call: Mapping[str, Any]) -> str:
        """The model's tool call id, made unique among every id this scope issued.

        A model can reuse a call id in a later turn, so a repeat gets ``#2``,
        ``#3`` and so on. Ids follow the order in which the workflow asks,
        which replays deterministically.
        """
        base = call.get("id") or ""
        if not base:
            self._unnamed += 1
            base = f"{call['name']}-{self._unnamed}"
        request_id, n = base, 1
        while request_id in self._issued:
            n += 1
            request_id = f"{base}#{n}"
        self._issued.add(request_id)
        return request_id


class _PendingCompile:
    """The approval scope for the sub-agent one task call may compile."""

    def __init__(self, scope: _ApprovalScope) -> None:
        self.scope: _ApprovalScope | None = scope


class _ApprovalState(AgentState[Any]):
    # By call, one entry per occurrence: the request to send, or None when it
    # needs no decision.
    temporal_approval_required: NotRequired[
        Annotated[dict[str, list[HITLRequest | None]], PrivateStateAttr]
    ]


def _call_key(call: Mapping[str, Any]) -> str:
    return json.dumps(
        [call.get("id") or "", call["name"], call.get("args")],
        sort_keys=True,
        default=str,
    )


def _last_ai_index(messages: Any) -> int | None:
    return next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if isinstance(messages[i], AIMessage)
        ),
        None,
    )


class _ApprovalPolicy(AgentMiddleware[Any, Any, Any]):
    """Evaluates ``interrupt_on`` where the native middleware does, without interrupting."""

    state_schema = _ApprovalState

    def __init__(
        self, native: HumanInTheLoopMiddleware, structured_output: set[str]
    ) -> None:
        super().__init__()
        self.native = native
        self.structured_output = structured_output

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Record the request for each guarded call of the model's message.

        Runs at the native middleware's place in the stack and evaluates
        ``when`` and ``description`` as it does, so they see the same state,
        runtime and call.

        Raises:
            ValueError: If a structured-output call that needs a decision was
                already answered by the model step: it never reaches a tool
                call, so no handler can be asked.
        """
        messages = state.get("messages") or []
        last = _last_ai_index(messages)
        if last is None:
            return {_REQUIRED_KEY: {}}
        answered = {
            (m.tool_call_id, m.name)
            for m in messages[last + 1 :]
            if isinstance(m, ToolMessage)
        }
        # Every call of the message, so the gate can tell a call changed after
        # this hook; None when it needs no decision.
        required: dict[str, list[HITLRequest | None]] = {}
        for call in messages[last].tool_calls:
            key = _call_key(call)
            config = self.native.interrupt_on.get(call["name"])
            request: HITLRequest | None = None
            if config is not None and self.native._should_interrupt(
                call, config, state, runtime
            ):
                if (
                    call["name"] in self.structured_output
                    and (call.get("id"), call["name"]) in answered
                ):
                    raise ValueError(
                        _STRUCTURED_OUTPUT_REFUSAL.format(name=call["name"])
                    )
                action, review = self.native._create_action_and_config(
                    call, config, state, runtime
                )
                request = {"action_requests": [action], "review_configs": [review]}
            required.setdefault(key, []).append(request)
        return {_REQUIRED_KEY: required}

    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Async variant of :meth:`after_model`."""
        return self.after_model(state, runtime)

    async def awrap_tool_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        """Apply a reviewer's edit here, where the native middleware applies it."""
        edit = _edit_var.get()
        if (
            edit is None
            or edit[0] is not self
            or edit[1] != request.tool_call.get("id")
        ):
            return await handler(request)
        executed = edit[2]
        request = self.native._apply_edit(request, executed)
        return self.native._annotate_edited_result(
            await handler(request), request, executed
        )


class _ApprovalGate(AgentMiddleware[Any, Any, Any]):
    """The outermost tool wrapper: asks the handler about each call the policy marked."""

    def __init__(self, scope: _ApprovalScope, policy: _ApprovalPolicy) -> None:
        super().__init__()
        self.scope = scope
        self.policy = policy
        self.native = policy.native

    def _review(self, request: Any) -> tuple[Any, HITLRequest] | None:
        """The call's interrupt_on config and request if it needs a decision."""
        call = request.tool_call
        recorded = request.state.get(_REQUIRED_KEY) or {}
        messages = request.state.get("messages") or []
        last = _last_ai_index(messages)
        current = Counter(
            _call_key(c)
            for c in (messages[last].tool_calls if last is not None else ())
        )
        if any(
            any(entries) and current[k] < len(entries)
            for k, entries in recorded.items()
        ):
            raise ValueError(
                "A tool call that needs approval was changed after "
                "interrupt_on was evaluated (by a later after-model hook); "
                "approval_handler cannot tell what the reviewer would approve."
            )
        key = _call_key(call)
        config = self.native.interrupt_on.get(call["name"])
        if config is None:
            return None
        hitl_request: HITLRequest | None
        if key in recorded:
            # Identical calls (same id, name and arguments): ask if any needs it.
            hitl_request = next((r for r in recorded[key] if r is not None), None)
            if hitl_request is None:
                return None
        else:
            # A guarded call the policy did not see is asked too.
            action, review = self.native._create_action_and_config(
                call, config, request.state, _graph_runtime(request)
            )
            hitl_request = {"action_requests": [action], "review_configs": [review]}
        if getattr(request.tool, "return_direct", False):
            raise ValueError(_RETURN_DIRECT_REFUSAL.format(name=call["name"]))
        return config, hitl_request

    async def awrap_tool_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        """Ask the approval handler about a guarded call, then apply its decision."""
        review = self._review(request)
        if review is None:
            return await _run_with_edit(None, handler, request)
        config, hitl_request = review
        call = request.tool_call
        request_id = self.scope.request_id(call)
        response = await self.scope.handler(request_id, hitl_request)
        decisions = response.get("decisions") if isinstance(response, Mapping) else None
        if not isinstance(decisions, list) or len(decisions) != 1:
            raise ValueError(
                "approval_handler must return a HITLResponse with exactly one "
                f"decision for tool call {request_id!r}; got {response!r}."
            )
        decision = decisions[0]
        # Raises, as the native middleware does, for a decision type the tool's
        # allowed_decisions does not allow.
        _, tool_message = self.native._process_decision(decision, call, config)
        if tool_message is not None:  # reject or respond: the tool does not run
            return tool_message
        edit = None
        if decision["type"] == "edit":
            # The policy's tool wrapper applies it, where the native one does.
            edit = (self.policy, call.get("id"), decision["edited_action"])
        return await _run_with_edit(edit, handler, request)

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        """Refuse a guarded call in the sync loop: waiting needs the workflow's event loop."""
        if self._review(request) is None:
            return handler(request)
        raise RuntimeError(
            "approval_handler needs the async agent loop (ainvoke); a guarded tool "
            "call cannot wait for a decision in a sync invoke."
        )


async def _run_with_edit(
    edit: tuple[Any, Any, Any] | None,
    handler: Callable[[Any], Awaitable[Any]],
    request: Any,
) -> Any:
    """Run the call with this edit, or none, so an outer call's edit never leaks in."""
    token = _edit_var.set(edit)
    try:
        return await handler(request)
    finally:
        _edit_var.reset(token)


def _graph_runtime(request: Any) -> Any:
    """The graph ``Runtime`` of the running node, as native HITL passes it.

    Falls back to the tool call's ``ToolRuntime`` outside a graph run.
    """
    try:
        runtime = get_runtime()
    except (RuntimeError, KeyError):
        runtime = None
    return runtime if runtime is not None else request.runtime


_STRUCTURED_OUTPUT_REFUSAL = (
    "approval_handler cannot gate the structured-output tool {name!r}: LangChain "
    "returns structured output from the model call, so the call never reaches "
    "the tool-call step where the handler waits. Remove {name!r} from "
    "interrupt_on, use the native interrupt (no approval_handler), or use a "
    "ProviderStrategy response format."
)

_RETURN_DIRECT_REFUSAL = (
    "approval_handler cannot gate the return_direct tool {name!r}: a decision "
    "that skips the tool (reject or respond) would end the agent as if the "
    "tool had run, where the native interrupt continues to the model. Remove "
    "{name!r} from interrupt_on, use the native interrupt (no "
    "approval_handler), or set return_direct=False."
)


def _structured_output_tool_names(response_format: Any) -> set[str]:
    """Names of the tools LangChain may use to return ``response_format``."""
    if response_format is None or isinstance(response_format, ProviderStrategy):
        return set()
    if not isinstance(response_format, ToolStrategy):
        # A bare schema or AutoStrategy becomes a ToolStrategy for models
        # without native structured output.
        schema = (
            response_format.schema
            if isinstance(response_format, AutoStrategy)
            else response_format
        )
        response_format = ToolStrategy(schema=schema)
    return {spec.name for spec in response_format.schema_specs}


def _with_approvals(create_agent: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a Deep Agents module's ``create_agent`` to split the native middleware."""

    @wraps(create_agent)
    def create(*args: Any, **kwargs: Any) -> Any:
        scope = _scope_var.get()
        stack: list[Any] = list(kwargs.get("middleware") or ())
        if scope is not None:
            structured_output = _structured_output_tool_names(
                kwargs.get("response_format")
            )
            native = [
                i for i, m in enumerate(stack) if type(m) is HumanInTheLoopMiddleware
            ]
            # More than one is refused by create_agent, as without a handler.
            if len(native) == 1:
                policy = _ApprovalPolicy(stack[native[0]], structured_output)
                stack[native[0]] = policy
                stack.insert(0, _ApprovalGate(scope, policy))
                kwargs["middleware"] = stack
                # Deep Agents strips private state before it runs a sub-agent,
                # but listed the keys before this one existed.
                for sub in stack:
                    if isinstance(sub, SubAgentMiddleware):
                        sub.private_state_keys |= {_REQUIRED_KEY}
        return create_agent(*args, **kwargs)

    setattr(create, _PATCHED, True)
    return create


def _in_compile_scope(fn: Callable[..., Any] | None) -> Callable[..., Any] | None:
    """Wrap a task tool function so its run-time compilation uses this scope.

    Each run with a response schema gets a fresh :class:`_PendingCompile`; a
    run without one, or a task tool built outside an approval scope, sets none,
    so nothing it runs compiles with an outer scope.
    """
    if fn is None:
        return None
    scope = _scope_var.get()

    def pending(kwargs: Mapping[str, Any]) -> _PendingCompile | None:
        # Deep Agents compiles the sub-agent again only for a response schema
        # in the task call's config.
        config = getattr(kwargs.get("runtime"), "config", None) or {}
        schema = (config.get("configurable") or {}).get(
            SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY
        )
        return _PendingCompile(scope) if scope and schema is not None else None

    if inspect.iscoroutinefunction(fn):

        @wraps(fn)
        async def run_async(*args: Any, **kwargs: Any) -> Any:
            token = _compile_var.set(pending(kwargs))
            try:
                return await fn(*args, **kwargs)
            finally:
                _compile_var.reset(token)

        return run_async

    @wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        token = _compile_var.set(pending(kwargs))
        try:
            return fn(*args, **kwargs)
        finally:
            _compile_var.reset(token)

    return run


def _install() -> None:
    """Patch Deep Agents' builders once per process.

    Outside an approval scope every patch calls straight through, so other
    agents are unaffected.
    """
    for name in _AGENT_BUILDERS:
        module = importlib.import_module(name)
        if not getattr(module.create_agent, _PATCHED, False):
            setattr(module, "create_agent", _with_approvals(module.create_agent))

    module = importlib.import_module(_TASK_TOOL_MODULE)
    build = getattr(module, _TASK_TOOL_BUILDER, None)
    compile_spec = getattr(module, _SUBAGENT_BUILDER, None)
    if build is None or compile_spec is None:
        raise ValueError(
            "approval_handler does not support this deepagents version: "
            f"{_TASK_TOOL_MODULE} does not build the task tool with "
            f"{_TASK_TOOL_BUILDER} and sub-agents with {_SUBAGENT_BUILDER}."
        )
    if not getattr(build, _PATCHED, False):

        @wraps(build)
        def build_task_tool(*args: Any, **kwargs: Any) -> Any:
            tool = build(*args, **kwargs)
            tool.func = _in_compile_scope(tool.func)
            tool.coroutine = _in_compile_scope(tool.coroutine)
            return tool

        setattr(build_task_tool, _PATCHED, True)
        setattr(module, _TASK_TOOL_BUILDER, build_task_tool)
    if not getattr(compile_spec, _PATCHED, False):

        @wraps(compile_spec)
        def create_sub_agent(*args: Any, **kwargs: Any) -> Any:
            pending = _compile_var.get()
            # The task tool compiles at run time only for a response schema,
            # and does so once per call.
            if (
                pending is None
                or pending.scope is None
                or kwargs.get("response_format") is None
            ):
                return compile_spec(*args, **kwargs)
            scope, pending.scope = pending.scope, None
            token = _scope_var.set(scope)
            try:
                return compile_spec(*args, **kwargs)
            finally:
                _scope_var.reset(token)

        setattr(create_sub_agent, _PATCHED, True)
        setattr(module, _SUBAGENT_BUILDER, create_sub_agent)


def _guarded_names(interrupt_on: Any) -> set[str]:
    return {name for name, config in (interrupt_on or {}).items() if config}


def _has_hitl(middleware: Any) -> bool:
    return any(isinstance(m, HumanInTheLoopMiddleware) for m in middleware or ())


def check_approval_config(kwargs: Mapping[str, Any]) -> None:
    """Fail at construction for a setup the approval handler cannot serve."""
    missing = [h for h in _NATIVE_HELPERS if not hasattr(HumanInTheLoopMiddleware, h)]
    if missing:
        raise ValueError(
            "approval_handler needs a langchain HumanInTheLoopMiddleware that "
            "applies decisions per tool call; this langchain version lacks "
            f"{', '.join(missing)}. Upgrade langchain."
        )
    interrupt_on = kwargs.get("interrupt_on")
    tools = kwargs.get("tools")
    agents = [("the agent", kwargs.get("response_format"), interrupt_on, tools, kwargs)]
    agents += [
        (
            f"sub-agent {spec.get('name')!r}",
            spec.get("response_format"),
            spec.get("interrupt_on", interrupt_on),
            spec.get("tools", tools),
            spec,
        )
        for spec in kwargs.get("subagents") or ()
        if isinstance(spec, Mapping)
    ]
    for who, response_format, policy, agent_tools, spec in agents:
        if _has_hitl(spec.get("middleware")):
            raise ValueError(
                f"In {who}: approval_handler cannot be combined with a "
                "HumanInTheLoopMiddleware in middleware=; configure approvals "
                "with interrupt_on."
            )
        for tool in agent_tools or ():
            name = getattr(tool, "name", None)
            if getattr(tool, "return_direct", False) and name in _guarded_names(policy):
                raise ValueError(
                    f"In {who}: " + _RETURN_DIRECT_REFUSAL.format(name=name)
                )
        both = _structured_output_tool_names(response_format) & _guarded_names(policy)
        if both:
            raise ValueError(
                f"In {who}: " + _STRUCTURED_OUTPUT_REFUSAL.format(name=sorted(both)[0])
            )


@contextmanager
def approval_scope(handler: ApprovalHandler | None) -> Generator[None]:
    """Compile the agents built in this block with ``handler``, or natively for None."""
    if handler is not None:
        _install()
    token = _scope_var.set(_ApprovalScope(handler) if handler is not None else None)
    try:
        yield
    finally:
        _scope_var.reset(token)
