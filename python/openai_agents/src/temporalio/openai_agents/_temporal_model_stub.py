from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from datetime import timedelta
from typing import Any, TypeVar, get_type_hints

from agents import (
    Agent,
    AgentOutputSchema,
    AgentOutputSchemaBase,
    CodeInterpreterTool,
    FileSearchTool,
    FunctionTool,
    Handoff,
    HostedMCPTool,
    ImageGenerationTool,
    InputGuardrailResult,
    InputGuardrailTripwireTriggered,
    Model,
    ModelResponse,
    ModelRetryAdvice,
    ModelRetryAdviceRequest,
    ModelRetryNormalizedError,
    ModelSettings,
    ModelTracing,
    RunResultStreaming,
    Tool,
    TResponseInputItem,
    WebSearchTool,
)
from agents.items import TResponseStreamEvent
from agents.models import get_default_model_settings
from agents.tool import (
    ApplyPatchTool,
    CustomTool,
    ShellTool,
    ToolSearchTool,
)
from openai.types.responses.response_prompt_param import ResponsePromptParam

from temporalio import workflow
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    FailureError,
    is_cancelled_exception,
)
from temporalio.openai_agents._background_responses import (
    BACKGROUND_RESPONSES_PATCH,
    ENDED_ERROR_TYPES,
    requests_background,
    retrieval_retry_policy,
    retry_delay,
)
from temporalio.openai_agents._errors import AgentsWorkflowError
from temporalio.openai_agents._invoke_model_activity import (
    ActivityModelInput,
    AgentOutputSchemaInput,
    ApplyPatchToolInput,
    BackgroundResponseInput,
    CancelBackgroundResponseInput,
    CustomToolInput,
    FunctionToolInput,
    HandoffInput,
    HostedMCPToolInput,
    ModelActivity,
    ModelTracingInput,
    ShellToolInput,
    StreamingActivityModelInput,
    ToolInput,
)
from temporalio.openai_agents._model_parameters import ModelActivityParameters
from temporalio.workflow import ActivityCancellationType

_In = TypeVar("_In")
_Out = TypeVar("_Out")

# The SDK reads an Activity's return type with typing.get_type_hints, which drops
# the type discriminator that TResponseStreamEvent carries in Annotated. When an
# event fails strict validation, the converter's lenient fallback then takes the
# first union member unless this process has cached the discriminator, so another
# Worker process could read response.completed as another event. The converter
# gets the full type instead, read from the Activity with Annotated kept.
_STREAM_EVENTS_TYPE: Any = get_type_hints(
    ModelActivity.invoke_model_activity_streaming, include_extras=True
)["return"]


class _StreamedRun:
    """Holds the ``RunResultStreaming`` of the streamed run in progress."""

    result: RunResultStreaming | None = None


# Set by the runner around ``Runner.run_streamed``; the run loop task copies it.
_current_streamed_run: ContextVar[_StreamedRun | None] = ContextVar(
    "temporal_openai_agents_streamed_run", default=None
)


def _parallel_input_guardrails() -> tuple[RunResultStreaming, asyncio.Task[Any]] | None:
    """Return the streamed run in progress and its parallel input guardrails task, if any."""
    streamed_run = _current_streamed_run.get()
    result = streamed_run.result if streamed_run is not None else None
    # This and _triggered_input_guardrail read private RunResultStreaming fields with
    # getattr: if an openai-agents release renames them, the stub stops watching the
    # guardrails instead of failing every streamed run.
    task = getattr(result, "_input_guardrails_task", None)
    if result is None or task is None:
        return None
    return result, task


def _triggered_input_guardrail(
    result: RunResultStreaming,
) -> InputGuardrailResult | None:
    """Return the parallel input guardrail result that tripped, if any."""
    return getattr(result, "_triggered_input_guardrail_result", None)


class _TemporalModelStub(Model):  # type:ignore[reportUnusedClass]
    """A stub that allows invoking models as Temporal activities."""

    def __init__(
        self,
        model_name: str | None,
        *,
        model_params: ModelActivityParameters,
        agent: Agent[Any] | None,
        current_agent: Callable[[], Agent[Any] | None] | None = None,
        current_run_model_settings: Callable[[], ModelSettings | None] | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_params = model_params
        self.agent = agent
        self._current_agent = current_agent
        self._current_run_model_settings = current_run_model_settings

    def _build_activity_input(
        self,
        *,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: ResponsePromptParam | None,
    ) -> tuple[ActivityModelInput, str | None]:
        def make_tool_info(tool: Tool) -> ToolInput:
            if isinstance(
                tool,
                (
                    FileSearchTool,
                    WebSearchTool,
                    ImageGenerationTool,
                    CodeInterpreterTool,
                    ToolSearchTool,
                ),
            ):
                return tool
            elif isinstance(tool, ShellTool):
                return ShellToolInput(
                    name=tool.name,
                    environment=tool.environment,
                )
            elif isinstance(tool, ApplyPatchTool):
                return ApplyPatchToolInput(name=tool.name)
            elif isinstance(tool, HostedMCPTool):
                return HostedMCPToolInput(tool_config=tool.tool_config)
            elif isinstance(tool, CustomTool):
                return CustomToolInput(tool_config=tool.tool_config)
            elif isinstance(tool, FunctionTool):
                return FunctionToolInput(
                    name=tool.name,
                    description=tool.description,
                    params_json_schema=tool.params_json_schema,
                    strict_json_schema=tool.strict_json_schema,
                    defer_loading=tool.defer_loading,
                    namespace=getattr(tool, "_tool_namespace", None),
                    namespace_description=getattr(
                        tool, "_tool_namespace_description", None
                    ),
                    allowed_callers=tool.allowed_callers,
                    output_json_schema=tool.output_json_schema,
                )
            else:
                # Raise a workflow failure rather than a plain exception, which would
                # fail the workflow task and leave the workflow retrying it forever.
                raise AgentsWorkflowError(
                    f"Tool {getattr(tool, 'name', type(tool).__name__)!r} "
                    f"({type(tool).__name__}) is not supported by the Temporal OpenAI "
                    "Agents plugin because it cannot be carried to the model activity: "
                    "LocalShellTool and ComputerTool wrap local executors or devices, "
                    "and ProgrammaticToolCallingTool is not supported yet. Remove it "
                    "from the agent's tools, or run the work in a Temporal activity "
                    "exposed with activity_as_tool()."
                )

        tool_infos = [make_tool_info(x) for x in tools]
        handoff_infos = [
            HandoffInput(
                tool_name=x.tool_name,
                tool_description=x.tool_description,
                input_json_schema=x.input_json_schema,
                agent_name=x.agent_name,
                strict_json_schema=x.strict_json_schema,
            )
            for x in handoffs
        ]
        if output_schema is not None and not isinstance(
            output_schema, AgentOutputSchema
        ):
            raise TypeError(
                f"Only AgentOutputSchema is supported by Temporal Model, got {type(output_schema).__name__}"
            )
        agent_output_schema = output_schema
        output_schema_input = (
            None
            if agent_output_schema is None
            else AgentOutputSchemaInput(
                output_type_name=agent_output_schema.name(),
                is_wrapped=agent_output_schema._is_wrapped,
                output_schema=agent_output_schema.json_schema()
                if not agent_output_schema.is_plain_text()
                else None,
                strict_json_schema=agent_output_schema.is_strict_json_schema(),
            )
        )

        activity_input = ActivityModelInput(
            model_name=self.model_name,
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tool_infos,
            output_schema=output_schema_input,
            handoffs=handoff_infos,
            tracing=ModelTracingInput(tracing.value),
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

        agent = self.agent
        if agent is None and self._current_agent is not None:
            agent = self._current_agent()

        if self.model_name is None and agent is not None:
            # Neither the agent nor the run named a model, so the activity's provider
            # will choose one. Record here, against this worker's environment, whether
            # the agent's settings are the SDK's implicit defaults for an unnamed model,
            # plus the run-level overrides, so the activity can align the defaults with
            # the model it resolves and then re-apply the overrides.
            activity_input["implicit_model_settings"] = (
                agent.model_settings == get_default_model_settings()
            )
            activity_input["run_model_settings"] = (
                self._current_run_model_settings()
                if self._current_run_model_settings is not None
                else None
            )

        if self.model_params.summary_override:
            summary = (
                self.model_params.summary_override
                if isinstance(self.model_params.summary_override, str)
                else (
                    self.model_params.summary_override.provide(
                        agent, system_instructions, input
                    )
                )
            )
        elif agent:
            summary = agent.name
        else:
            summary = None

        return activity_input, summary

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: ResponsePromptParam | None,
    ) -> ModelResponse:
        activity_input, summary = self._build_activity_input(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            tracing=tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

        # Checked only for background calls, so that other calls record no marker.
        if requests_background(model_settings) and workflow.patched(
            BACKGROUND_RESPONSES_PATCH
        ):
            return await self._get_background_response(activity_input, summary)
        return await self._execute(
            ModelActivity.invoke_model_activity, activity_input, summary
        )

    async def _get_background_response(
        self, activity_input: ActivityModelInput, summary: str | None
    ) -> ModelResponse:
        """Run a model call in OpenAI's background mode: submit it, then check it until it ends.

        A response that ends without an answer is replaced by a new one, by the model call's
        retry policy, counting each response as an attempt, and none starts after the model
        call's ``schedule_to_close_timeout`` from the first. Temporal can't retry this itself:
        its retry policy repeats one activity, and a new response needs the submit activity.
        When retrieval fails for another reason, or the call is cancelled with a cancellation
        type other than ``ABANDON``, the response is cancelled at OpenAI.
        """
        timeout = self.model_params.schedule_to_close_timeout
        deadline = workflow.now() + timeout if timeout else None
        attempt = 0
        while True:
            attempt += 1
            response_id = await self._execute(
                ModelActivity.submit_background_response, activity_input, summary
            )
            if response_id is None:
                # The activity can't read the response with this Worker's provider.
                return await self._execute(
                    ModelActivity.invoke_model_activity, activity_input, summary
                )
            try:
                return await self._execute(
                    ModelActivity.retrieve_background_response,
                    BackgroundResponseInput(**activity_input, response_id=response_id),
                    summary,
                    retrieval=True,
                )
            # A cancel arrives as an ActivityError whose cause is a CancelledError, even
            # while retrieval waits for its next attempt, or as asyncio.CancelledError
            # while a local activity waits in a Workflow timer. A local activity's own
            # failure arrives bare, not in an ActivityError.
            except (FailureError, asyncio.CancelledError) as e:
                cause = e.cause if isinstance(e, ActivityError) else e
                if not (
                    isinstance(cause, ApplicationError)
                    and cause.type in ENDED_ERROR_TYPES
                ):
                    # The response may still run.
                    if not (
                        is_cancelled_exception(e)
                        and self.model_params.cancellation_type
                        == ActivityCancellationType.ABANDON
                    ):
                        await self._cancel_background_response(
                            response_id, activity_input, summary
                        )
                    raise
                delay = retry_delay(
                    self.model_params.retry_policy,
                    attempt,
                    cause,
                    None if deadline is None else deadline - workflow.now(),
                )
                if delay is None:
                    raise
            await workflow.sleep(delay)

    async def _cancel_background_response(
        self, response_id: str, activity_input: ActivityModelInput, summary: str | None
    ) -> None:
        """Cancel a background response at OpenAI. A failure is logged, not raised."""
        try:
            await self._execute(
                ModelActivity.cancel_background_response,
                CancelBackgroundResponseInput(
                    response_id=response_id,
                    model_settings=activity_input["model_settings"],
                ),
                summary,
            )
        except FailureError:
            workflow.logger.warning(
                "Could not cancel OpenAI background response %s; it may run to the end",
                response_id,
                exc_info=True,
            )

    async def _execute(
        self,
        activity: Callable[[ModelActivity, _In], Awaitable[_Out]],
        input: _In,
        summary: str | None,
        *,
        retrieval: bool = False,
    ) -> _Out:
        """Run an activity of the model call with the options in ``model_params``."""
        schedule_to_close_timeout = self.model_params.schedule_to_close_timeout
        retry_policy = self.model_params.retry_policy
        if retrieval:
            schedule_to_close_timeout = self.model_params.background_retrieval_timeout
            retry_policy = retrieval_retry_policy(
                self.model_params.background_retrieval_retry_policy
            )
        if self.model_params.use_local_activity:
            return await workflow.execute_local_activity_method(
                activity,
                input,
                summary=summary,
                schedule_to_close_timeout=schedule_to_close_timeout,
                schedule_to_start_timeout=self.model_params.schedule_to_start_timeout,
                start_to_close_timeout=self.model_params.start_to_close_timeout,
                retry_policy=retry_policy,
                cancellation_type=self.model_params.cancellation_type,
                # Shorter than any wait between checks, so that each wait is a Workflow
                # timer. A wait in the Worker would hold the Workflow Task open.
                local_retry_threshold=timedelta(milliseconds=1) if retrieval else None,
            )
        return await workflow.execute_activity_method(
            activity,
            input,
            summary=summary,
            task_queue=self.model_params.task_queue,
            schedule_to_close_timeout=schedule_to_close_timeout,
            schedule_to_start_timeout=self.model_params.schedule_to_start_timeout,
            start_to_close_timeout=self.model_params.start_to_close_timeout,
            heartbeat_timeout=self.model_params.heartbeat_timeout,
            retry_policy=retry_policy,
            cancellation_type=self.model_params.cancellation_type,
            versioning_intent=self.model_params.versioning_intent,
            priority=self.model_params.priority,
        )

    def get_retry_advice(
        self, request: ModelRetryAdviceRequest
    ) -> ModelRetryAdvice | None:
        """Mark a guardrail trip that ``stream_response`` raises as an abort.

        The framework runs ``stream_response`` inside its model retry loop, but raises
        a native trip outside it, so a ``ModelSettings.retry`` policy is never asked
        about a trip.
        """
        if isinstance(request.error, InputGuardrailTripwireTriggered):
            return ModelRetryAdvice(normalized=ModelRetryNormalizedError(is_abort=True))
        return None

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: ResponsePromptParam | None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        # Streaming relies on activity heartbeats to hear a cancel and notice a
        # lost worker, and on WorkflowStreamClient.from_within_activity() to
        # signal partial results back to the workflow. Local activities support
        # neither: their result commits with the workflow task, so there
        # is no independent task to heartbeat against or to send signals
        # from.
        if self.model_params.use_local_activity:
            raise ValueError(
                "Streaming is incompatible with use_local_activity "
                "(local activities do not support heartbeats or the "
                "workflow stream signal channel)."
            )

        topic = self.model_params.streaming_topic
        if topic is None:
            raise ValueError(
                "Runner.run_streamed requires "
                "ModelActivityParameters.streaming_topic to be set."
            )

        base_input, summary = self._build_activity_input(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            tracing=tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        streaming_input: StreamingActivityModelInput = {
            **base_input,
            "streaming_topic": topic,
            "streaming_batch_interval": self.model_params.streaming_batch_interval,
        }
        if self.model_params.streaming_return_terminal_events_only:
            streaming_input["streaming_return_terminal_events_only"] = True

        # The activity publishes each event to the topic as the model sends it, but the
        # framework only checks the parallel input guardrails against the events it yields
        # after the activity returns. So once one of them trips, don't start the activity,
        # or cancel it: it then publishes an error event and stops. The framework records
        # the trip before it waits for the other guardrails to clean up, so act on the
        # record without waiting for the guardrails task to finish.
        guardrails = _parallel_input_guardrails()
        if guardrails is not None:
            triggered = _triggered_input_guardrail(guardrails[0])
            if triggered is not None:
                raise InputGuardrailTripwireTriggered(triggered)

        # Scheduled by name, so that result_type applies (a callable's declared
        # return type would replace it).
        handle = workflow.start_activity(
            ModelActivity.invoke_model_activity_streaming.__name__,
            streaming_input,
            result_type=_STREAM_EVENTS_TYPE,
            summary=summary,
            task_queue=self.model_params.task_queue,
            schedule_to_close_timeout=self.model_params.schedule_to_close_timeout,
            schedule_to_start_timeout=self.model_params.schedule_to_start_timeout,
            start_to_close_timeout=self.model_params.start_to_close_timeout,
            heartbeat_timeout=self.model_params.heartbeat_timeout,
            retry_policy=self.model_params.retry_policy,
            cancellation_type=self.model_params.cancellation_type,
            versioning_intent=self.model_params.versioning_intent,
            priority=self.model_params.priority,
        )

        cancelled_for: list[InputGuardrailResult] = []
        watcher: asyncio.Task[None] | None = None
        if guardrails is not None and not guardrails[1].done():
            result, task = guardrails

            async def cancel_on_tripwire() -> None:
                await workflow.wait_condition(
                    lambda: (
                        _triggered_input_guardrail(result) is not None or task.done()
                    )
                )
                triggered = _triggered_input_guardrail(result)
                if triggered is not None and not handle.done():
                    cancelled_for.append(triggered)
                    handle.cancel()

            watcher = asyncio.create_task(cancel_on_tripwire())
        try:
            events: list[TResponseStreamEvent] = await handle
        except ActivityError:
            if cancelled_for:
                raise InputGuardrailTripwireTriggered(cancelled_for[0]) from None
            raise
        finally:
            if watcher is not None:
                watcher.cancel()
        for event in events:
            yield event
