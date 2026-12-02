"""Client and worker interceptors that carry NeMo Relay context through Temporal.

* Client outbound (optional): propagate the caller's Relay scope into ``start_workflow``.
* Workflow inbound/outbound: mint a root for the run (the first execution run id, so the Relay
  trajectory and OpenTelemetry trace survive continue-as-new) and stamp every activity start with
  the propagation context. A governed tool call also gets the tool record, and starts on the
  activity's governed entry point (see :mod:`._entry_points`). Child workflows and
  continue-as-new carry the context too.
* Activity inbound: rebuild an isolated Relay scope stack from the headers, open a scope for the
  activity attempt, and run governed entry points through ``nemo_relay.tools.execute`` so Relay
  guardrails and middleware apply.

Nothing in the workflow-side classes imports ``nemo_relay``, and nothing here imports an agent
framework: any activity gets the context, whichever plugin started it.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import json
import logging
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar, NoReturn

import temporalio.activity
import temporalio.client
import temporalio.converter
import temporalio.worker
import temporalio.workflow
from temporalio.exceptions import ApplicationError
from temporalio.nemo_relay import _governance
from temporalio.nemo_relay._approvals import approval_key
from temporalio.nemo_relay._context import (
    context_from_headers,
    propagation_context,
    scope_stack_from_headers,
    tool_from_headers,
    with_header,
)
from temporalio.nemo_relay._entry_points import (
    GOVERNED_ACTIVITY_PREFIX,
    governed_activity_type,
    is_governed_activity_type,
)
from temporalio.nemo_relay._errors import (
    CONTEXT_HEADER,
    RELAY_APPROVAL_REQUIRED,
    RELAY_GUARDRAIL_REJECTED,
    RELAY_REWRITE_UNSUPPORTED,
    TOOL_HEADER,
)
from temporalio.nemo_relay._policy import governed_call

logger = logging.getLogger(__name__)

MODEL_ACTIVITY_TYPES = frozenset(
    {"invoke_model_activity", "invoke_model_activity_streaming"}
)
"""OpenAI Agents SDK model activities; they get an ``Agent`` scope so LLM spans nest under them."""

_GUARDRAIL_REJECTED_MARKER = "guardrail rejected"


class NeMoRelayInterceptor(
    temporalio.client.Interceptor, temporalio.worker.Interceptor
):
    """Propagates Relay context and runs governed tool activities through Relay middleware.

    A governed tool call runs on an activity type that :class:`~._plugin.NeMoRelayPlugin`
    registers, so governed tools need the plugin, not this interceptor alone.
    """

    def __init__(
        self,
        *,
        propagate_client_context: bool = False,
        flush_on_activity_end: bool = True,
        agent_activities: bool | Collection[str] = False,
    ) -> None:
        """Create the interceptor.

        Args:
            propagate_client_context: When true, ``start_workflow`` captures the caller's current
                Relay propagation context so the workflow run continues the caller's trajectory.
                Off by default because Relay synthesizes a root even when no scope is active.
            flush_on_activity_end: Await ``nemo_relay.subscribers.flush_async()`` before an
                activity completes so its events are exported before Temporal records the result.
            agent_activities: Activity types whose attempt scope is a Relay ``Agent`` scope
                instead of a ``Function`` scope. ``True`` selects every activity. Relay's ATIF
                exporter writes one trajectory per top-level ``Agent`` scope, so set this for
                activities that are an agent step, such as LangGraph nodes. The OpenAI Agents
                model activities always get an ``Agent`` scope, and a governed tool never does.
        """
        super().__init__()
        self._propagate_client_context = propagate_client_context
        self._flush_on_activity_end = flush_on_activity_end
        self._agent_activities: bool | frozenset[str] = (
            agent_activities
            if isinstance(agent_activities, bool)
            else frozenset(
                [agent_activities]
                if isinstance(agent_activities, str)
                else agent_activities
            )
        )

    def _is_agent_activity(self, activity_type: str, *, governed_tool: bool) -> bool:
        if activity_type in MODEL_ACTIVITY_TYPES:
            return True
        if governed_tool:
            return False
        if isinstance(self._agent_activities, bool):
            return self._agent_activities
        return activity_type in self._agent_activities

    def intercept_client(
        self, next: temporalio.client.OutboundInterceptor
    ) -> temporalio.client.OutboundInterceptor:
        """Wrap client calls."""
        return _ClientOutbound(next, self)

    def intercept_activity(
        self, next: temporalio.worker.ActivityInboundInterceptor
    ) -> temporalio.worker.ActivityInboundInterceptor:
        """Wrap activity execution."""
        return _ActivityInbound(next, self)

    def workflow_interceptor_class(
        self, input: temporalio.worker.WorkflowInterceptorClassInput
    ) -> type[_WorkflowInbound]:
        """Return the workflow interceptor class (config bound as a class attribute)."""
        config = self

        class _Bound(_WorkflowInbound):
            _config = config

        return _Bound


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------


class _ClientOutbound(temporalio.client.OutboundInterceptor):
    def __init__(
        self, next: temporalio.client.OutboundInterceptor, config: NeMoRelayInterceptor
    ) -> None:
        super().__init__(next)
        self._config = config

    async def start_workflow(
        self, input: temporalio.client.StartWorkflowInput
    ) -> temporalio.client.WorkflowHandle[Any, Any]:
        if (
            self._config._propagate_client_context
            and CONTEXT_HEADER not in input.headers
        ):
            import nemo_relay

            ctx = json.loads(nemo_relay.capture_propagation_context().to_json())
            input.headers = with_header(input.headers, CONTEXT_HEADER, ctx)
        return await super().start_workflow(input)


# --------------------------------------------------------------------------------------------
# Workflow
# --------------------------------------------------------------------------------------------


class _WorkflowInbound(temporalio.worker.WorkflowInboundInterceptor):
    _config: ClassVar[NeMoRelayInterceptor]

    def __init__(self, next: temporalio.worker.WorkflowInboundInterceptor) -> None:
        super().__init__(next)
        self._context: dict[str, Any] | None = None

    def init(self, outbound: temporalio.worker.WorkflowOutboundInterceptor) -> None:
        super().init(_WorkflowOutbound(outbound, self))

    def _ensure_context(self, headers: Mapping[str, Any]) -> dict[str, Any]:
        if self._context is None:
            ctx = context_from_headers(headers)
            if ctx is not None:
                # A context that a client or a parent workflow sent goes on as it came, with
                # the W3C trace it carries. Only a missing root is filled in.
                root = ctx.get("root_uuid") or ctx.get("parent_uuid")
                self._context = {**ctx, "root_uuid": root}
            else:
                # A server-minted UUID that is stable across continue-as-new and retries.
                run_id = temporalio.workflow.info().first_execution_run_id
                self._context = propagation_context(run_id, run_id)
        return self._context

    # Workflow code starts an activity from the run method or from a signal or update handler.
    # Each of them records that the interceptor is in place before that code runs.
    async def execute_workflow(
        self, input: temporalio.worker.ExecuteWorkflowInput
    ) -> Any:
        self._ensure_context(input.headers)
        _governance.mark_interceptor_present()
        return await super().execute_workflow(input)

    async def handle_signal(self, input: temporalio.worker.HandleSignalInput) -> None:
        _governance.mark_interceptor_present()
        return await super().handle_signal(input)

    async def handle_update_handler(
        self, input: temporalio.worker.HandleUpdateInput
    ) -> Any:
        _governance.mark_interceptor_present()
        return await super().handle_update_handler(input)

    def current_context(self) -> dict[str, Any]:
        # A signal or update handler can start an activity before execute_workflow runs.
        return dict(self._ensure_context(temporalio.workflow.info().headers))


class _WorkflowOutbound(temporalio.worker.WorkflowOutboundInterceptor):
    def __init__(
        self,
        next: temporalio.worker.WorkflowOutboundInterceptor,
        inbound: _WorkflowInbound,
    ) -> None:
        super().__init__(next)
        self._inbound = inbound

    def _stamp(self, input: Any, activity_name: str) -> None:
        headers = with_header(
            input.headers, CONTEXT_HEADER, self._inbound.current_context()
        )
        record = _governance.consume_next_start(activity_name)
        if record is not None:
            headers = with_header(
                headers,
                TOOL_HEADER,
                {
                    "tool_name": record.tool_name,
                    "tool_call_id": record.tool_call_id,
                    "attempt_kind": record.attempt_kind,
                },
            )
            # A worker that has the activity but not the plugin does not have this type, so it
            # cannot run the call with no guardrail.
            input.activity = governed_activity_type(activity_name)
        input.headers = headers

    def start_activity(
        self, input: temporalio.worker.StartActivityInput
    ) -> temporalio.workflow.ActivityHandle[Any]:
        self._stamp(input, input.activity)
        return super().start_activity(input)

    def start_local_activity(
        self, input: temporalio.worker.StartLocalActivityInput
    ) -> temporalio.workflow.ActivityHandle[Any]:
        self._stamp(input, input.activity)
        return super().start_local_activity(input)

    async def start_child_workflow(
        self, input: temporalio.worker.StartChildWorkflowInput
    ) -> temporalio.workflow.ChildWorkflowHandle[Any, Any]:
        # The child's activities join the parent's trajectory instead of starting their own.
        input.headers = with_header(
            input.headers, CONTEXT_HEADER, self._inbound.current_context()
        )
        return await super().start_child_workflow(input)

    def continue_as_new(self, input: temporalio.worker.ContinueAsNewInput) -> NoReturn:
        # The first run id already survives continue-as-new. A root sent by a client or a parent
        # workflow does not, unless the next run gets it in its headers.
        input.headers = with_header(
            input.headers, CONTEXT_HEADER, self._inbound.current_context()
        )
        super().continue_as_new(input)


# --------------------------------------------------------------------------------------------
# Activity
# --------------------------------------------------------------------------------------------

_PAYLOAD_CONVERTER = temporalio.converter.PayloadConverter.default


def _jsonable(value: Any) -> Any:
    """Convert an activity argument or result into JSON-compatible data for Relay events."""
    try:
        payload = _PAYLOAD_CONVERTER.to_payload(value)
        if payload.metadata.get("encoding", b"").startswith(b"json/"):
            return json.loads(payload.data)
    except Exception:  # pragma: no cover - defensive
        pass
    return str(value)


def _positional_parameters(
    fn: Any,
) -> tuple[list[inspect.Parameter], inspect.Parameter | None]:
    """Return the parameters that take positional arguments by name, and ``*args`` if any."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):  # pragma: no cover - builtins etc.
        params = []
    named = [
        p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return named, next((p for p in params if p.kind is p.VAR_POSITIONAL), None)


def bind_activity_args(fn: Any, args: Sequence[Any]) -> dict[str, Any]:
    """Bind positional activity arguments to parameter names (this is what guardrails see).

    The arguments that ``*args`` takes are bound to its name as a list, the shape the tool's
    schema gives them, so a guardrail can check them by name.
    """
    named, variadic = _positional_parameters(fn)
    bound: dict[str, Any] = {
        param.name: _jsonable(value) for param, value in zip(named, args)
    }
    rest = args[len(named) :]
    if variadic is not None:
        bound[variadic.name] = [_jsonable(value) for value in rest]
    else:
        for offset, value in enumerate(rest):
            bound[f"arg{len(named) + offset}"] = _jsonable(value)
    return bound


def unbind_activity_args(
    fn: Any,
    args: Sequence[Any],
    bound: Mapping[str, Any],
    rewritten: Any,
    arg_types: Sequence[Any] | None,
    converter: temporalio.converter.PayloadConverter,
) -> Sequence[Any]:
    """Return the activity's positional arguments for the arguments Relay hands the tool.

    A request or execution intercept can rewrite the bound arguments. A value that Relay left
    as it was keeps the activity's own object. A rewritten value is converted to its parameter's
    type, as the worker converts the activity's input.

    Args:
        fn: The activity function.
        args: The positional arguments the activity was started with.
        bound: Those arguments as :func:`bind_activity_args` gave them to Relay.
        rewritten: The arguments Relay passes to the tool callback.
        arg_types: The parameter types from the activity's definition, if it has them.
        converter: The activity's payload converter.

    Raises:
        ApplicationError: Non-retryable, of type ``RelayRewriteUnsupported``, when the rewrite
            does not fit the activity: the arguments are not an object, one was added or
            removed, or a value does not convert to its parameter's type.
    """
    if rewritten == bound:
        return args

    def unsupported(detail: str) -> ApplicationError:
        return ApplicationError(
            "A NeMo Relay intercept rewrote the tool's arguments in a way the activity "
            f"cannot take: {detail}",
            type=RELAY_REWRITE_UNSUPPORTED,
            non_retryable=True,
        )

    if not isinstance(rewritten, dict):
        raise unsupported("the arguments are no longer a JSON object")
    # An activity takes its arguments by position, so a new name has no parameter to go to and
    # a missing one leaves a parameter without a value.
    if added := sorted(set(rewritten) - set(bound)):
        raise unsupported(f"it added {', '.join(added)}")
    if removed := sorted(set(bound) - set(rewritten)):
        raise unsupported(f"it removed {', '.join(removed)}")

    def convert(name: str, value: Any, hint: Any) -> Any:
        if hint is None:
            return value
        try:
            return converter.from_payload(converter.to_payload(value), hint)
        except Exception as err:
            raise unsupported(
                f"the new value of {name} is not of the parameter's type"
            ) from err

    named, variadic = _positional_parameters(fn)
    rebuilt: list[Any] = []
    for index, (param, value) in enumerate(zip(named, args)):
        if rewritten[param.name] == bound[param.name]:
            rebuilt.append(value)
            continue
        hint = arg_types[index] if arg_types and index < len(arg_types) else None
        rebuilt.append(convert(param.name, rewritten[param.name], hint))
    # The definition has no types for the arguments past the named ones, so the worker decoded
    # them as plain JSON values, and the rewritten ones are taken the same way.
    rest = list(args[len(named) :])
    if variadic is not None:
        if rewritten[variadic.name] != bound[variadic.name]:
            if not isinstance(rewritten[variadic.name], list):
                raise unsupported(f"{variadic.name} is no longer a list")
            rest = list(rewritten[variadic.name])
    else:
        for offset in range(len(rest)):
            name = f"arg{len(named) + offset}"
            if rewritten[name] != bound[name]:
                rest[offset] = rewritten[name]
    return [*rebuilt, *rest]


class _ActivityOutbound(temporalio.worker.ActivityOutboundInterceptor):
    """Keeps the details of the activity's last heartbeat for the plugin's own heartbeats.

    A retry of an activity starts from the details of its last heartbeat. A heartbeat from the
    plugin's timer with no details would take them away.
    """

    def __init__(self, next: temporalio.worker.ActivityOutboundInterceptor) -> None:
        super().__init__(next)
        self._details: Sequence[Any] | None = None

    def heartbeat(self, *details: Any) -> None:
        self._details = details
        super().heartbeat(*details)

    def beat(self) -> None:
        """Send a heartbeat with the details the activity last recorded."""
        details = self._details
        if details is None:
            # The activity has sent none in this attempt, so the last attempt's still count.
            details = temporalio.activity.info().heartbeat_details
        super().heartbeat(*details)


class _ActivityInbound(temporalio.worker.ActivityInboundInterceptor):
    def __init__(
        self,
        next: temporalio.worker.ActivityInboundInterceptor,
        config: NeMoRelayInterceptor,
    ) -> None:
        super().__init__(next)
        self._config = config
        self._outbound: _ActivityOutbound | None = None

    def init(self, outbound: temporalio.worker.ActivityOutboundInterceptor) -> None:
        self._outbound = _ActivityOutbound(outbound)
        super().init(self._outbound)

    @contextmanager
    def _heartbeating(self, *, now: bool = False) -> Generator[None]:
        """Heartbeat at half the activity's heartbeat timeout while the block runs.

        The plugin's own work takes time that the activity's code cannot heartbeat for: the
        guardrails, the approval lookup and Relay's intercepts before it, and the flush after
        it. The beats come from a timer, so slow work is not mistaken for a lost worker.

        Args:
            now: Also heartbeat at once. The activity's own last heartbeat can be almost a
                whole timeout old.
        """
        timeout = temporalio.activity.info().heartbeat_timeout
        outbound = self._outbound
        if not timeout or outbound is None:
            yield
            return

        async def beat(interval: float) -> None:
            while True:
                await asyncio.sleep(interval)
                # Not temporalio.activity.heartbeat: while a sync activity runs on its
                # executor, that call waits for this event loop.
                outbound.beat()

        if now:
            outbound.beat()
        task = asyncio.create_task(beat(timeout.total_seconds() / 2))
        try:
            yield
        finally:
            # Not awaited: awaiting it here could swallow a cancel of the activity.
            task.cancel()

    async def execute_activity(
        self, input: temporalio.worker.ExecuteActivityInput
    ) -> Any:
        info = temporalio.activity.info()
        # The activity type says that the call is governed. A header alone does not: any worker
        # that has the activity could take a call under the activity's own type.
        governed = is_governed_activity_type(info.activity_type)
        stack = scope_stack_from_headers(input.headers)
        tool = tool_from_headers(input.headers) if governed else None
        if governed and (stack is None or tool is None):
            raise ApplicationError(
                f"Activity {info.activity_type} runs a governed tool, and this start does not "
                "have the headers that governed_activity_as_tool sends",
                non_retryable=True,
            )
        if stack is None:
            return await super().execute_activity(input)

        import nemo_relay
        from nemo_relay import scope, subscribers

        metadata: Any = {
            "temporal.workflow_id": info.workflow_id,
            "temporal.run_id": info.workflow_run_id,
            "temporal.activity_type": info.activity_type,
            "temporal.activity_id": info.activity_id,
            "temporal.attempt": info.attempt,
            "temporal.task_queue": info.task_queue,
            "session.id": info.workflow_id,
        }
        scope_type = (
            nemo_relay.ScopeType.Agent
            if self._config._is_agent_activity(
                info.activity_type, governed_tool=tool is not None
            )
            else nemo_relay.ScopeType.Function
        )
        # A governed tool heartbeats on a timer for the whole attempt. Any other activity
        # heartbeats for itself, so for it the timer covers only the flush at the end. A slow
        # exporter must not let the heartbeat timeout pass after the activity's work is done:
        # Temporal would run that work again.
        with contextlib.ExitStack() as heartbeats:
            if governed:
                heartbeats.enter_context(self._heartbeating())
            try:
                with nemo_relay.use_scope_stack(stack):
                    with scope.scope(
                        f"RunActivity:{info.activity_type}",
                        scope_type,
                        metadata=metadata,
                    ):
                        if tool is None:
                            return await super().execute_activity(input)
                        return await self._execute_governed_tool(input, tool)
            finally:
                if self._config._flush_on_activity_end:
                    if not governed:
                        heartbeats.enter_context(self._heartbeating(now=True))
                    await subscribers.flush_async()

    async def _execute_governed_tool(
        self, input: temporalio.worker.ExecuteActivityInput, tool: dict[str, Any]
    ) -> Any:
        import nemo_relay
        from nemo_relay import scope, tools

        tool_name = str(
            tool.get("tool_name")
            or temporalio.activity.info().activity_type.removeprefix(
                GOVERNED_ACTIVITY_PREFIX
            )
        )
        tool_call_id = str(
            tool.get("tool_call_id") or temporalio.activity.info().activity_id
        )
        attempt_kind = str(tool.get("attempt_kind") or "initial")
        args = bind_activity_args(input.fn, input.args)

        definition = temporalio.activity._Definition.from_callable(input.fn)
        arg_types = definition.arg_types if definition else None
        converter = temporalio.activity.payload_converter()

        raised: list[BaseException] = []
        # Each result of the activity, with the JSON form Relay got for it.
        results: list[tuple[Any, Any]] = []

        # An execution intercept can call this more than once, or not at all.
        async def run(rewritten: Any) -> Any:
            try:
                # A request or execution intercept can rewrite the arguments. The activity
                # runs with what Relay hands the tool, not with its own input.
                result = await self.next.execute_activity(
                    dataclasses.replace(
                        input,
                        args=unbind_activity_args(
                            input.fn, input.args, args, rewritten, arg_types, converter
                        ),
                    )
                )
            except BaseException as err:
                raised.append(err)
                raise
            sent = _jsonable(result)
            results.append((result, sent))
            return nemo_relay.ToolExecutionResult(sent)

        # An approval covers one tool call, so a guardrail built with requires_temporal_approval
        # has to know which call it is asked about. It records on the call that it rejected it.
        with governed_call(tool_call_id, attempt_kind) as call:
            try:
                outcome = await tools.execute(
                    tool_name,
                    args,
                    run,
                    tool_call_id=tool_call_id,
                    metadata={"temporal.attempt_kind": attempt_kind},
                )
            except BaseException as err:
                if raised:
                    # Relay can flatten a callback's exception into RuntimeError; surface the
                    # original so Temporal keeps its retry semantics (e.g. non-retryable
                    # ApplicationError).
                    raise raised[-1] from None
                message = str(err)
                if not (
                    isinstance(err, RuntimeError)
                    and _GUARDRAIL_REJECTED_MARKER in message
                ):
                    raise
                reason = message.split(":", 1)[1].strip() if ":" in message else message
                if call.approval_required and attempt_kind == "initial":
                    # The workflow asks a person once, for the first attempt.
                    scope.event(
                        "approval_requested",
                        data={
                            "tool_name": tool_name,
                            "tool_call_id": tool_call_id,
                            "attempt_kind": attempt_kind,
                            "reason": reason,
                        },
                    )
                raise ApplicationError(
                    f"NeMo Relay guardrail rejected tool {tool_name!r}: {reason}",
                    {
                        "tool_name": tool_name,
                        "tool_call_id": tool_call_id,
                        "attempt_kind": attempt_kind,
                        "reason": reason,
                        # The workflow keys the approval on these, the arguments the guardrail
                        # saw. The model's JSON can differ from them: a default it left out, a
                        # value the tool's schema coerced.
                        "args": args,
                        "approval_key": approval_key(tool_name, args),
                    },
                    # A person's approval lets the call through only when the guardrail that
                    # rejected it is one that looks for an approval.
                    type=(
                        RELAY_APPROVAL_REQUIRED
                        if call.approval_required
                        else RELAY_GUARDRAIL_REJECTED
                    ),
                    non_retryable=True,
                ) from err
        # An execution intercept can answer for the tool or reshape its result, so the tool's
        # result is what Relay returns. When that is what the activity returned, the activity's
        # own object goes back, with its type.
        for result, sent in reversed(results):
            if sent == outcome.result:
                return result
        return outcome.result
