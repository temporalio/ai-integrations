import asyncio
import json
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from strands import Agent
from strands.hooks import (
    AfterInvocationEvent,
    BeforeInvocationEvent,
    BeforeToolCallEvent,
    HookOrder,
    HookProvider,
    HookRegistry,
)
from strands.models import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.exceptions import ContextWindowOverflowException
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

from temporalio import workflow
from temporalio.common import Priority, RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.workflow import ActivityCancellationType, VersioningIntent

from ._bytes_values import decode_event
from ._model_activity import (
    ModelActivity,
    _InvokeModelInput,
    _InvokeModelResult,
    _ModelConfig,
    _ModelConfigInput,
    _StreamingInvokeModelInput,
)

# Strands' tool executor stores these ``invocation_state`` entries before every
# tool call, "for backwards compatibility" (``ToolExecutor._stream`` in
# ``strands/tools/executors/_executor.py``): the agent and its model, the
# agent's ``messages`` list and ``system_prompt``, and a ``tool_config`` built
# from its tool registry. The last three JSON-serialize, so from the first tool
# call on they would be recorded with every model call next to the call's own
# messages, system prompt and tool specs, doubling the input and growing with
# the conversation. Strands documents ``invocation_state`` as the caller's
# state, and nothing in Strands reads the four non-``agent`` entries: they are
# left over from early releases that passed them to module-style tools as
# keyword arguments. A worker model gets the same values as ``stream()``
# arguments. Delete ``_ExecutorWrites`` once a Strands release stops storing
# them and the dependency floor reaches it.
_EXECUTOR_KEYS = ("agent", "model", "messages", "system_prompt", "tool_config")


@dataclass
class _Invocation:
    state: dict[str, Any]
    written: dict[str, Any] = field(default_factory=dict)
    ended: bool = False


class _ExecutorWrites(HookProvider):
    """Records the ``invocation_state`` values Strands' tool executor stores.

    The executor updates the state just before it fires ``BeforeToolCallEvent``,
    so a callback that runs ahead of every other hook sees the objects it
    stored. A model call drops an entry only while the entry still holds that
    object: a caller's entry under one of these names reaches the worker model
    until the executor overwrites it, and an entry a hook or tool replaces
    afterwards keeps its new value. Nothing is compared by equality, so a value
    equal to the agent's own is still the caller's, and no caller ``__eq__``
    runs.
    """

    def __init__(self) -> None:
        # Keyed by ``id()`` of the invocation's state, which each entry holds,
        # so the id is not reused while the entry exists. Direct tool calls
        # (``agent.tool.<name>()``) run outside an invocation, and no model call
        # reads their state, so they are not recorded.
        self._invocations: dict[int, _Invocation] = {}

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        """Register the callbacks that track the executor's writes."""
        registry.add_callback(BeforeInvocationEvent, self._begin)
        registry.add_callback(
            BeforeToolCallEvent, self._record, order=HookOrder.SDK_FIRST
        )
        registry.add_callback(AfterInvocationEvent, self._end)

    def _begin(self, event: BeforeInvocationEvent) -> None:
        state = event.invocation_state
        # A resumed or continued invocation starts again with the same state,
        # which still holds the executor's values, so its record is kept.
        # Records of other ended invocations are dropped here.
        self._invocations = {
            key: invocation
            for key, invocation in self._invocations.items()
            if not invocation.ended or invocation.state is state
        }
        invocation = self._invocations.get(id(state))
        if invocation is None:
            self._invocations[id(state)] = _Invocation(state)
        else:
            invocation.ended = False

    def _record(self, event: BeforeToolCallEvent) -> None:
        state = event.invocation_state
        invocation = self._invocations.get(id(state))
        if invocation is not None:
            invocation.written.update(
                (key, state[key]) for key in _EXECUTOR_KEYS if key in state
            )

    def _end(self, event: AfterInvocationEvent) -> None:
        invocation = self._invocations.get(id(event.invocation_state))
        if invocation is not None:
            invocation.ended = True

    def wrote(self, state: dict[str, Any], key: str, value: Any) -> bool:
        """Whether ``value`` is the object the executor stored under ``key``."""
        invocation = self._invocations.get(id(state))
        return (
            invocation is not None
            and key in invocation.written
            and invocation.written[key] is value
        )


class TemporalModel(Model):
    """A Strands ``Model`` that runs ``stream()`` as a Temporal activity.

    ``model_name`` selects which factory the plugin will invoke worker-side; it
    must match a key in ``StrandsPlugin(models={...})``. Construction of this
    ``TemporalModel`` itself does no I/O, so it is safe to instantiate at
    module level.

    ``heartbeat_timeout`` defaults to 10 seconds. The model activities heartbeat
    on a timer at half of it, so a cancel reaches a running model call and a lost
    worker is noticed. Pass ``heartbeat_timeout=None`` to turn heartbeats off.
    The timer runs on the worker's event loop, so a model factory or model call
    that blocks the loop for longer than the timeout fails with a heartbeat
    timeout (see the README).

    When ``streaming_topic`` is set, each ``StreamEvent`` is also published to
    the named topic on the workflow's
    :class:`temporalio.contrib.workflow_streams.WorkflowStream` for external
    consumers.
    """

    def __init__(
        self,
        model_name: str | None = None,
        *,
        task_queue: str | None = None,
        schedule_to_close_timeout: timedelta | None = None,
        schedule_to_start_timeout: timedelta | None = None,
        start_to_close_timeout: timedelta | None = None,
        heartbeat_timeout: timedelta | None = timedelta(seconds=10),
        retry_policy: RetryPolicy | None = None,
        cancellation_type: ActivityCancellationType = ActivityCancellationType.TRY_CANCEL,
        versioning_intent: VersioningIntent | None = None,
        summary: str | None = None,
        priority: Priority = Priority.default,
        streaming_topic: str | None = None,
        streaming_batch_interval: timedelta = timedelta(milliseconds=100),
    ) -> None:
        """Configure the model name, activity options, and streaming settings."""
        self._model_name = model_name
        self._streaming_topic = streaming_topic
        self._streaming_batch_interval = streaming_batch_interval
        self._options: dict[str, Any] = {
            "task_queue": task_queue,
            "schedule_to_close_timeout": schedule_to_close_timeout,
            "schedule_to_start_timeout": schedule_to_start_timeout,
            "start_to_close_timeout": start_to_close_timeout,
            "heartbeat_timeout": heartbeat_timeout,
            "retry_policy": retry_policy,
            "cancellation_type": cancellation_type,
            "versioning_intent": versioning_intent,
            "summary": summary,
            "priority": priority,
        }
        self._config: dict[str, Any] = {}
        self._config_loaded = False
        self._config_load: asyncio.Task[None] | None = None
        self._stateful = False
        # TemporalAgent registers it on the agent's hooks.
        self._executor_writes = _ExecutorWrites()

    def _filter_state(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return the ``invocation_state`` entries to send with a model call.

        Drops the agent that ``Agent._run_loop`` stores under ``agent``, the
        values Strands' tool executor stores (``_ExecutorWrites``) and, with a
        debug log, the entries that don't JSON-serialize.
        """
        clean: dict[str, Any] = {}
        dropped: list[str] = []
        for key, value in state.items():
            if key == "agent" and isinstance(value, Agent) and value.model is self:
                continue
            if self._executor_writes.wrote(state, key, value):
                continue
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                dropped.append(key)
                continue
            clean[key] = value
        if dropped:
            workflow.logger.debug(
                f"Dropping non-serializable invocation_state keys: {dropped}"
            )
        return clean

    def update_config(self, **_model_config: Any) -> None:
        """No-op; the real model is configured worker-side via the plugin's factories."""
        return None

    def get_config(self) -> dict[str, Any]:
        """Return the worker-side model's ``model_id`` and ``context_window_limit``.

        They are empty until ``TemporalAgent`` loads them before its first
        invocation.
        """
        return dict(self._config)

    @property
    def config(self) -> dict[str, Any]:
        """The loaded config; Strands' tracing reads ``model_id`` from it."""
        return self._config

    @property
    def stateful(self) -> bool:
        """Whether the worker-side model keeps the conversation server-side."""
        return self._stateful

    async def _load_config(self) -> None:
        """Read the worker-side model's config once, as an activity.

        Callers that overlap share one read: a later invocation after the
        first was cancelled, or reentrant invocations. A caller's cancellation
        does not cancel the shared read; a failed read is retried by the next
        invocation.
        """
        if self._config_loaded:
            return
        if self._config_load is None:
            self._config_load = asyncio.create_task(self._read_config())
        await asyncio.shield(self._config_load)

    async def _read_config(self) -> None:
        # The config read runs synchronously, so it can't heartbeat.
        options = dict(self._options)
        options["heartbeat_timeout"] = None
        try:
            result: _ModelConfig = await workflow.execute_activity_method(
                ModelActivity.get_model_config,
                _ModelConfigInput(model_name=self._model_name),
                **options,
            )
        except BaseException:
            self._config_load = None
            raise
        if result.model_id is not None:
            self._config["model_id"] = result.model_id
        if result.context_window_limit is not None:
            self._config["context_window_limit"] = result.context_window_limit
        self._stateful = result.stateful
        self._config_loaded = True

    def structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
        """Not supported; use ``TemporalAgent(structured_output_model=...)`` instead."""
        raise NotImplementedError(
            "TemporalModel.structured_output is not supported. Use "
            "TemporalAgent(structured_output_model=...) which routes structured "
            "output through stream() via the structured_output_tool."
        )

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        """Run the model via the registered Temporal activity and yield events."""
        clean_state = self._filter_state(invocation_state) if invocation_state else {}
        # A stateful model gets a copy of the agent's model state and returns the
        # updated state, through activity types that only workers with stateful
        # support register.
        model_state: dict[str, Any] | None = kwargs.get("model_state")
        sent_state = dict(model_state or {}) if self._stateful else None
        try:
            if self._streaming_topic is not None:
                streaming_input = _StreamingInvokeModelInput(
                    model_name=self._model_name,
                    messages=messages,
                    invocation_state=clean_state,
                    tool_specs=tool_specs,
                    system_prompt=system_prompt,
                    tool_choice=tool_choice,
                    system_prompt_content=system_prompt_content,
                    streaming_topic=self._streaming_topic,
                    streaming_batch_interval_seconds=self._streaming_batch_interval.total_seconds(),
                    model_state=sent_state,
                )
                if sent_state is None:
                    events = await workflow.execute_activity_method(
                        ModelActivity.invoke_model_streaming,
                        streaming_input,
                        **self._options,
                    )
                else:
                    result = await workflow.execute_activity_method(
                        ModelActivity.invoke_stateful_model_streaming,
                        streaming_input,
                        **self._options,
                    )
                    events = _apply_state(result, model_state)
            else:
                invoke_input = _InvokeModelInput(
                    model_name=self._model_name,
                    messages=messages,
                    invocation_state=clean_state,
                    tool_specs=tool_specs,
                    system_prompt=system_prompt,
                    tool_choice=tool_choice,
                    system_prompt_content=system_prompt_content,
                    model_state=sent_state,
                )
                if sent_state is None:
                    events = await workflow.execute_activity_method(
                        ModelActivity.invoke_model,
                        invoke_input,
                        **self._options,
                    )
                else:
                    result = await workflow.execute_activity_method(
                        ModelActivity.invoke_stateful_model,
                        invoke_input,
                        **self._options,
                    )
                    events = _apply_state(result, model_state)
        except ActivityError as error:
            # Model providers raise ContextWindowOverflowException when the prompt is
            # too long, and Strands recovers by reducing the conversation and retrying.
            # The activity fails with a typed ApplicationError, so rebuild the Strands
            # exception here, where Strands' event loop can catch it.
            cause = error.__cause__
            if (
                isinstance(cause, ApplicationError)
                and cause.type == ContextWindowOverflowException.__name__
            ):
                raise ContextWindowOverflowException(cause.message) from error
            raise
        for event in events:
            yield decode_event(event)


def _apply_state(
    result: _InvokeModelResult, model_state: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Copy a stateful model's updated state into the agent's and return its events."""
    if model_state is not None:
        model_state.clear()
        model_state.update(result.model_state)
    return result.events
