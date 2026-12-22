"""Integration tests for OpenAI Agents streaming support.

Streaming is opt-in via ``Runner.run_streamed``. Events flow back to the
workflow through ``RunResultStreaming.stream_events()`` (in batch after
each model activity completes) and to external consumers in real time
via the configured stream topic.
"""

import asyncio
import base64
import json
import logging
import uuid
import weakref
from collections.abc import AsyncIterator
from dataclasses import dataclass, fields
from datetime import timedelta
from typing import Any

import openai._models
import pydantic
import pytest
from agents import (
    Agent,
    AgentHookContext,
    AgentHooks,
    AgentOutputSchemaBase,
    GuardrailFunctionOutput,
    Handoff,
    InputGuardrailTripwireTriggered,
    Model,
    ModelResponse,
    ModelRetrySettings,
    ModelSettings,
    ModelTracing,
    RetryPolicyContext,
    RunConfig,
    RunContextWrapper,
    Runner,
    RunResultStreaming,
    Tool,
    ToolCallOutputItem,
    TResponseInputItem,
    Usage,
    function_tool,
    input_guardrail,
)
from agents.exceptions import ModelBehaviorError
from agents.items import TResponseStreamEvent
from agents.models import get_default_model_settings
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseErrorEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextConfig,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
)
from openai.types.shared import Reasoning
from openai.types.shared.response_format_text import ResponseFormatText

from temporalio import activity, workflow
from temporalio.api.common.v1 import Payload
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.common import RetryPolicy
from temporalio.contrib.workflow_streams import WorkflowStream, WorkflowStreamClient
from temporalio.converter import (
    ActivitySerializationContext,
    DataConverter,
    EncodingPayloadConverter,
    SerializationContext,
    WithSerializationContext,
)
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.openai_agents import (
    ModelActivityParameters,
    OpenAIAgentsPlugin,
    OpenAIPayloadConverter,
    _heartbeat_decorator,
)
from temporalio.openai_agents._invoke_model_activity import StreamEventList
from temporalio.openai_agents.testing import AgentEnvironment
from temporalio.worker import Replayer
from temporalio.workflow import ActivityCancellationType
from tests.helpers import assert_eventually, new_worker

logger = logging.getLogger(__name__)


class StreamingTestModel(Model):
    """Test model that yields text deltas followed by a ResponseCompletedEvent."""

    __test__ = False

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> ModelResponse:
        return ModelResponse(
            output=[
                ResponseOutputMessage(
                    id="msg_test",
                    content=[
                        ResponseOutputText(
                            text="Hello world!",
                            annotations=[],
                            type="output_text",
                            logprobs=[],
                        )
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            ],
            usage=Usage(),
            response_id=None,
        )

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        # Yield text deltas
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta="Hello ",
            item_id="item1",
            output_index=0,
            sequence_number=0,
            type="response.output_text.delta",
            logprobs=[],
        )
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta="world!",
            item_id="item1",
            output_index=0,
            sequence_number=1,
            type="response.output_text.delta",
            logprobs=[],
        )

        # Yield the final completed event
        response = Response(
            id="resp_test",
            created_at=0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="test",
            object="response",
            output=[
                ResponseOutputMessage(
                    id="msg_test",
                    content=[
                        ResponseOutputText(
                            text="Hello world!",
                            annotations=[],
                            type="output_text",
                            logprobs=[],
                        )
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            ],
            parallel_tool_calls=True,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
            truncation="disabled",
            usage=ResponseUsage(
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                input_tokens_details=InputTokensDetails.model_validate(
                    {"cached_tokens": 0, "cache_write_tokens": 0}
                ),
                output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            ),
        )
        yield ResponseCompletedEvent(
            response=response, sequence_number=2, type="response.completed"
        )


class DriftedStreamingTestModel(StreamingTestModel):
    """Streams a final event that fails the openai SDK's strict validation.

    Its usage has no ``cache_write_tokens``, which the SDK requires, as when the
    API stops sending a field.
    """

    __test__ = False

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        async for event in super().stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            **kwargs,
        ):
            if isinstance(event, ResponseCompletedEvent) and event.response.usage:
                event.response.usage.input_tokens_details = (
                    InputTokensDetails.model_construct(cached_tokens=0)
                )
            yield event


def empty_openai_discriminator_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from the openai discriminator cache of a fresh process.

    The openai SDK fills this cache when it parses an event that fails strict
    validation, so a Worker process that did not run the model Activity has it
    empty.
    """
    monkeypatch.setattr(
        openai._models, "DISCRIMINATOR_CACHE", weakref.WeakKeyDictionary()
    )


class Base64TextJSONConverter(EncodingPayloadConverter, WithSerializationContext):
    """JSON with ``text`` and ``delta`` strings base64-encoded on the wire.

    It records the context it decoded each streamed result in.
    """

    contexts: list[SerializationContext | None] = []

    def __init__(self, context: SerializationContext | None = None) -> None:
        self._json = OpenAIPayloadConverter().converters[b"json/plain"]
        self._context = context

    @property
    def encoding(self) -> str:
        return "json/x-base64-text"

    def with_context(self, context: SerializationContext) -> "Base64TextJSONConverter":
        return Base64TextJSONConverter(context)

    @staticmethod
    def _map_text(value: Any, convert: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: convert(item)
                if key in ("text", "delta") and isinstance(item, str)
                else Base64TextJSONConverter._map_text(item, convert)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [Base64TextJSONConverter._map_text(item, convert) for item in value]
        return value

    def to_payload(self, value: Any) -> Payload | None:
        payload = self._json.to_payload(value)
        if payload is None:
            return None
        data = self._map_text(
            json.loads(payload.data), lambda s: base64.b64encode(s.encode()).decode()
        )
        return Payload(
            metadata={"encoding": self.encoding.encode()},
            data=json.dumps(data).encode(),
        )

    def from_payload(self, payload: Payload, type_hint: type | None = None) -> Any:
        if b"response.completed" in payload.data:
            Base64TextJSONConverter.contexts.append(self._context)
        data = self._map_text(
            json.loads(payload.data), lambda s: base64.b64decode(s).decode()
        )
        return self._json.from_payload(
            Payload(
                metadata={"encoding": b"json/plain"}, data=json.dumps(data).encode()
            ),
            type_hint,
        )


class Base64TextPayloadConverter(OpenAIPayloadConverter):
    """An accepted OpenAIPayloadConverter with its own JSON wire form."""

    def __init__(self) -> None:
        super().__init__()
        self._set_converters(
            *(
                Base64TextJSONConverter() if c.encoding == "json/plain" else c
                for c in self.converters.values()
            )
        )


@workflow.defn
class StreamingOpenAIWorkflow:
    """Test workflow that opts into streaming via ``Runner.run_streamed``.

    Workflow code consumes events from ``stream_events()`` and exposes
    the seen event types via a query so the test can verify both the
    in-workflow iteration and the external stream subscriber observe the
    same events.
    """

    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.stream = WorkflowStream()
        self.workflow_event_types: list[str] = []

    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent[None](
            name="Assistant",
            instructions="You are a test agent.",
        )
        result = Runner.run_streamed(starting_agent=agent, input=prompt)
        async for event in result.stream_events():
            raw = getattr(event, "data", None)
            event_type = getattr(raw, "type", None)
            if event_type is not None:
                self.workflow_event_types.append(event_type)
        return result.final_output

    @workflow.query
    def get_workflow_event_types(self) -> list[str]:
        return self.workflow_event_types


@workflow.defn
class StreamingRequiresTopicWorkflow:
    """Workflow that opts into ``Runner.run_streamed`` while the model
    plugin was configured without a ``streaming_topic``.

    The stub raises before scheduling the streaming activity; this
    propagates out of ``Runner.run_streamed`` and fails the workflow.
    """

    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent[None](
            name="Assistant",
            instructions="You are a test agent.",
        )
        result = Runner.run_streamed(starting_agent=agent, input=prompt)
        async for _ in result.stream_events():
            pass
        return result.final_output


@pytest.mark.asyncio
async def test_streaming_publishes_raw_events(client: Client):
    """Both the workflow consumer (via stream_events) and the stream
    topic see the same native OpenAI events, in order, with no
    normalization."""
    async with AgentEnvironment(
        model=StreamingTestModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-test-{uuid.uuid4()}"

        async with new_worker(
            client, StreamingOpenAIWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await client.start_workflow(
                StreamingOpenAIWorkflow.run,
                "Hello",
                id=workflow_id,
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )

            stream = WorkflowStreamClient.create(client, workflow_id)
            published: list[TResponseStreamEvent] = []

            async def collect_events() -> None:
                async for item in stream.subscribe(
                    ["events"],
                    from_offset=0,
                    # TResponseStreamEvent is a discriminated union
                    # (Annotated[..., Discriminator]); Pydantic decodes
                    # it via TypeAdapter at runtime, but the type
                    # checkers see ``Annotated`` rather than ``type``.
                    result_type=TResponseStreamEvent,  # type: ignore[arg-type,call-overload]
                    poll_cooldown=timedelta(milliseconds=50),
                ):
                    published.append(item.data)
                    if item.data.type == "response.completed":
                        break

            collect_task = asyncio.create_task(collect_events())
            result = await handle.result()
            await asyncio.wait_for(collect_task, timeout=10.0)

            workflow_event_types = await handle.query(
                StreamingOpenAIWorkflow.get_workflow_event_types
            )

    assert result == "Hello world!"

    published_types = [e.type for e in published]
    assert published_types == [
        "response.output_text.delta",
        "response.output_text.delta",
        "response.completed",
    ], f"Unexpected published event sequence: {published_types}"

    deltas = [e.delta for e in published if e.type == "response.output_text.delta"]
    assert deltas == ["Hello ", "world!"]

    # Workflow-side iteration sees the same model events in the same order.
    assert workflow_event_types == published_types


@pytest.mark.asyncio
async def test_streaming_drifted_event_in_fresh_process(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """A final event that fails strict validation decodes as itself in every process.

    The live run's process has the openai discriminator cache filled, as the
    process whose model Activity parsed the event would. The history then
    replays in a process with the cache empty, as another Worker process.
    """
    with pytest.raises(pydantic.ValidationError):
        InputTokensDetails.model_validate({"cached_tokens": 0})
    empty_openai_discriminator_cache(monkeypatch)
    # openai's stream parser fills the cache when it parses such an event.
    openai._models.construct_type(
        type_=TResponseStreamEvent, value={"type": "response.completed"}
    )
    async with AgentEnvironment(
        model=DriftedStreamingTestModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client,
            StreamingOpenAIWorkflow,
            max_cached_workflows=0,
            workflow_failure_exception_types=[ModelBehaviorError],
        ) as worker:
            handle = await client.start_workflow(
                StreamingOpenAIWorkflow.run,
                "Hello",
                id=f"openai-streaming-drifted-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == "Hello world!"
            history = await handle.fetch_history()

    empty_openai_discriminator_cache(monkeypatch)
    await Replayer(
        workflows=[StreamingOpenAIWorkflow],
        plugins=[
            OpenAIAgentsPlugin(
                model_params=ModelActivityParameters(streaming_topic="events")
            )
        ],
    ).replay_workflow(history)


@pytest.mark.asyncio
async def test_streaming_result_reuses_validator_across_runs(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    """Each workflow run decodes streamed results with one shared validator.

    Each run has its own payload converter. The union of stream events is large,
    so a validator built again for each run makes each run slow.
    """
    validators: list[Any] = []
    original_init = pydantic.TypeAdapter.__init__

    def recording_init(
        self: pydantic.TypeAdapter[Any], type: Any, *args: Any, **kwargs: Any
    ) -> None:
        original_init(self, type, *args, **kwargs)
        if type is StreamEventList:
            validators.append(self.validator)

    monkeypatch.setattr(pydantic.TypeAdapter, "__init__", recording_init)
    async with AgentEnvironment(
        model=StreamingTestModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingOpenAIWorkflow, max_cached_workflows=0
        ) as worker:
            for _ in range(2):
                result = await client.execute_workflow(
                    StreamingOpenAIWorkflow.run,
                    "Hello",
                    id=f"openai-streaming-validator-{uuid.uuid4()}",
                    task_queue=worker.task_queue,
                    execution_timeout=timedelta(seconds=30),
                )
                assert result == "Hello world!"

    # Without a workflow cache, each run decodes with a new converter.
    assert len(validators) >= 2
    assert all(v is StreamEventList.__pydantic_validator__ for v in validators)


@pytest.mark.asyncio
async def test_streaming_uses_configured_payload_converter(client: Client):
    """Streamed results decode with an accepted OpenAIPayloadConverter subclass.

    Its wire form differs from plain JSON, and it gets the Activity's
    serialization context, as before the fix.
    """
    Base64TextJSONConverter.contexts.clear()
    config = client.config()
    config["data_converter"] = DataConverter(
        payload_converter_class=Base64TextPayloadConverter
    )
    client = Client(**config)
    async with AgentEnvironment(
        model=StreamingTestModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingOpenAIWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await client.start_workflow(
                StreamingOpenAIWorkflow.run,
                "Hello",
                id=f"openai-streaming-converter-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == "Hello world!"
            history = await handle.fetch_history()

    (completed,) = (
        e
        for e in history.events
        if e.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_COMPLETED
    )
    (result,) = completed.activity_task_completed_event_attributes.result.payloads
    assert result.metadata["encoding"] == b"json/x-base64-text"
    assert b"Hello world!" not in result.data
    assert any(
        isinstance(c, ActivitySerializationContext)
        and c.activity_type == "invoke_model_activity_streaming"
        for c in Base64TextJSONConverter.contexts
    ), Base64TextJSONConverter.contexts


@pytest.mark.asyncio
async def test_streaming_requires_topic(client: Client):
    """``Runner.run_streamed`` fails fast when the plugin has no topic
    configured. The error is raised in ``stream_response`` before any
    streaming activity is scheduled."""
    async with AgentEnvironment(
        model=StreamingTestModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic=None,
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingRequiresTopicWorkflow, max_cached_workflows=0
        ) as worker:
            with pytest.raises(WorkflowFailureError) as exc_info:
                await client.execute_workflow(
                    StreamingRequiresTopicWorkflow.run,
                    "Hi",
                    id=f"openai-streaming-requires-topic-{uuid.uuid4()}",
                    task_queue=worker.task_queue,
                    execution_timeout=timedelta(seconds=30),
                )

    assert "streaming_topic" in str(exc_info.value.cause)


@pytest.mark.asyncio
async def test_streaming_rejects_local_activity(client: Client):
    """``Runner.run_streamed`` fails fast when the plugin is configured
    with ``use_local_activity=True``. Local activities support neither
    heartbeats nor the workflow-stream signal channel."""
    async with AgentEnvironment(
        model=StreamingTestModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
            use_local_activity=True,
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingRequiresTopicWorkflow, max_cached_workflows=0
        ) as worker:
            with pytest.raises(WorkflowFailureError) as exc_info:
                await client.execute_workflow(
                    StreamingRequiresTopicWorkflow.run,
                    "Hi",
                    id=f"openai-streaming-rejects-local-{uuid.uuid4()}",
                    task_queue=worker.task_queue,
                    execution_timeout=timedelta(seconds=30),
                )

    assert "use_local_activity" in str(exc_info.value.cause)


class RecordingStreamingModel(StreamingTestModel):
    """Streaming test model that exposes a model name and records each call's settings."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.settings: list[ModelSettings] = []

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        self.settings.append(model_settings)
        async for event in super().stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            **kwargs,
        ):
            yield event


@workflow.defn
class StreamingRunOverrideWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        # Names no model; the run sets a reasoning effort explicitly.
        agent = Agent[None](name="Assistant", instructions="You are a test agent.")
        result = Runner.run_streamed(
            starting_agent=agent,
            input=prompt,
            run_config=RunConfig(
                model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
            ),
        )
        async for _ in result.stream_events():
            pass
        return result.final_output


async def test_streamed_run_level_model_settings_survive_the_alignment(
    client: Client, monkeypatch: pytest.MonkeyPatch
):
    # Same case as the non-streamed test: implicit gpt-5 defaults merged
    # with a run-level effort of "low" equal the defaults, the provider
    # resolves gpt-5.4, and the run-level effort must survive.
    monkeypatch.setenv("OPENAI_DEFAULT_MODEL", "gpt-5")
    model = RecordingStreamingModel("gpt-5.4")
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingRunOverrideWorkflow, max_cached_workflows=0
        ) as worker:
            await client.execute_workflow(
                StreamingRunOverrideWorkflow.run,
                "Hello",
                id=f"openai-streaming-settings-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
    assert model.settings == [
        get_default_model_settings("gpt-5.4").resolve(
            ModelSettings(reasoning=Reasoning(effort="low"))
        )
    ]
    assert model.settings[0].reasoning is not None
    assert model.settings[0].reasoning.effort == "low"


class SyncToolStreamingModel(StreamingTestModel):
    """Streams a call to the sync ``add`` tool, then the base model's reply."""

    def __init__(self, *, tool_call_in_item_done: bool = False) -> None:
        self.calls = 0
        self.tool_call_in_item_done = tool_call_in_item_done

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        self.calls += 1
        async for event in super().stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            **kwargs,
        ):
            if self.calls == 1 and isinstance(event, ResponseCompletedEvent):
                tool_call = ResponseFunctionToolCall(
                    arguments='{"a":2,"b":3}',
                    call_id="call-add",
                    name="add",
                    type="function_call",
                    id="item-add",
                    status="completed",
                )
                if self.tool_call_in_item_done:
                    yield ResponseOutputItemDoneEvent(
                        item=tool_call,
                        output_index=0,
                        sequence_number=event.sequence_number,
                        type="response.output_item.done",
                    )
                    event = event.model_copy(
                        update={
                            "response": event.response.model_copy(
                                update={"output": []}
                            ),
                            "sequence_number": event.sequence_number + 1,
                        }
                    )
                else:
                    response = event.response.model_copy(update={"output": [tool_call]})
                    event = event.model_copy(update={"response": response})
            yield event


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@workflow.defn
class StreamingSyncToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[Any]:
        agent = Agent[None](
            name="Assistant",
            instructions="You are a test agent.",
            tools=[function_tool(add)],
        )
        result = Runner.run_streamed(starting_agent=agent, input=prompt)
        async for _ in result.stream_events():
            pass
        return [
            item.output
            for item in result.new_items
            if isinstance(item, ToolCallOutputItem)
        ]


@pytest.mark.parametrize(
    "tool_call_in_item_done",
    [False, True],
    ids=["completed-output", "item-done"],
)
@pytest.mark.parametrize("terminal_only", [False, True], ids=["full", "compact"])
async def test_streamed_run_runs_sync_function_tools(
    client: Client, tool_call_in_item_done: bool, terminal_only: bool
):
    model = SyncToolStreamingModel(tool_call_in_item_done=tool_call_in_item_done)
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
            streaming_return_terminal_events_only=terminal_only,
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingSyncToolWorkflow, max_cached_workflows=0
        ) as worker:
            outputs = await client.execute_workflow(
                StreamingSyncToolWorkflow.run,
                "Add 2 and 3",
                id=f"openai-streaming-sync-tool-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
    # The sync tool ran in the streamed run, so the model got its result.
    assert outputs == [5]
    assert model.calls == 2


class HoldingStreamingModel(StreamingTestModel):
    """Streaming test model that sends its first delta, then, on the activity's first
    attempt, waits up to ``hold`` seconds (10 by default) before the rest. With a
    ``response_id``, it starts with a ``response.created`` event for that response.

    Records the attempts and whether its stream was cancelled during the wait.
    """

    def __init__(self, hold: float = 10, response_id: str | None = None) -> None:
        self.hold = hold
        self.response_id = response_id
        self.cancelled = False
        self.attempts: list[int] = []

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        events = super().stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            **kwargs,
        )
        attempt = activity.info().attempt
        self.attempts.append(attempt)
        if self.response_id is not None:
            yield ResponseCreatedEvent(
                response=Response(
                    id=self.response_id,
                    created_at=0,
                    model="test",
                    object="response",
                    output=[],
                    parallel_tool_calls=True,
                    tool_choice="auto",
                    tools=[],
                    status="in_progress",
                ),
                sequence_number=0,
                type="response.created",
            )
        yield await anext(events)
        if attempt == 1:
            try:
                await asyncio.sleep(self.hold)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        async for event in events:
            yield event


@input_guardrail
async def refuse_after_a_second(
    _context: RunContextWrapper[None],
    _agent: Agent,
    _input: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:
    """Runs in parallel with the model call (the default) and trips after one second."""
    await workflow.sleep(1)
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)


@input_guardrail
async def clean_up_slowly(
    _context: RunContextWrapper[None],
    _agent: Agent,
    _input: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:
    """A parallel guardrail that takes 12 s to clean up when the framework cancels it."""
    try:
        await workflow.sleep(60)
    except asyncio.CancelledError:
        await workflow.sleep(12)
        raise
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)


class DelayModelCall(AgentHooks[None]):
    """Delays the model call by two seconds, so the guardrail trips before it."""

    async def on_start(self, context: AgentHookContext[None], agent: Agent) -> None:
        await workflow.sleep(2)


@dataclass
class GuardrailRun:
    trip: bool = True
    sibling: bool = False
    delay_model: bool = False
    # Give the agent a ModelSettings.retry policy that retries every error.
    retry: bool = False
    # Stay open until the subscriber has read the activity's last event.
    hold_open: bool = True


@workflow.defn
class StreamingInputGuardrailWorkflow:
    @workflow.init
    def __init__(self, run: GuardrailRun) -> None:
        self.stream = WorkflowStream()
        self.subscriber_done = False

    @workflow.signal
    def finish(self) -> None:
        self.subscriber_done = True

    @workflow.run
    async def run(self, run: GuardrailRun) -> str:
        guardrails = [refuse_after_a_second] if run.trip else []
        if run.sibling:
            guardrails.append(clean_up_slowly)
        retries_asked = 0

        def retry_every_error(_context: RetryPolicyContext) -> bool:
            nonlocal retries_asked
            retries_asked += 1
            return True

        agent = Agent[None](
            name="Assistant",
            instructions="You are a test agent.",
            input_guardrails=guardrails,
            hooks=DelayModelCall() if run.delay_model else None,
        )
        if run.retry:
            agent.model_settings = ModelSettings(
                retry=ModelRetrySettings(max_retries=3, policy=retry_every_error)
            )
        result = Runner.run_streamed(starting_agent=agent, input="Hello")
        try:
            async for _ in result.stream_events():
                pass
        except InputGuardrailTripwireTriggered:
            output = "refused"
        else:
            output = str(result.final_output)
        if retries_asked:
            output += f" after asking to retry {retries_asked} times"
        if run.hold_open:
            await workflow.wait_condition(lambda: self.subscriber_done)
        return output


async def collect_until_the_end(
    client: Client,
    workflow_id: str,
    published: list[TResponseStreamEvent] | None = None,
) -> list[TResponseStreamEvent]:
    """Read the topic into ``published`` until an ``error`` or ``response.completed`` event."""
    stream = WorkflowStreamClient.create(client, workflow_id)
    if published is None:
        published = []
    async for item in stream.subscribe(
        ["events"],
        from_offset=0,
        result_type=TResponseStreamEvent,  # type: ignore[arg-type,call-overload]
        poll_cooldown=timedelta(milliseconds=50),
    ):
        published.append(item.data)
        if item.data.type in ("error", "response.completed"):
            break
    return published


async def streaming_activity_count(handle: WorkflowHandle[Any, Any]) -> int:
    count = 0
    async for event in handle.fetch_history_events():
        if (
            event.HasField("activity_task_scheduled_event_attributes")
            and event.activity_task_scheduled_event_attributes.activity_type.name
            == "invoke_model_activity_streaming"
        ):
            count += 1
    return count


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True], ids=["alone", "sibling-cleaning-up"])
async def test_streaming_input_guardrail_trip_stops_the_topic(
    client: Client, sibling: bool
):
    """A parallel input guardrail that trips while the model is streaming cancels the
    streaming activity: topic subscribers get an error event that names the response,
    not the rest of the answer and ``response.completed``. The cancel does not wait for
    the other parallel guardrails to finish cleaning up."""
    # The model stub reads these private fields, and stops watching the guardrails
    # if they are renamed.
    assert {"_input_guardrails_task", "_triggered_input_guardrail_result"} <= {
        f.name for f in fields(RunResultStreaming)
    }
    model = HoldingStreamingModel(response_id="resp_held")
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=3),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-guardrail-{uuid.uuid4()}"

        async with new_worker(
            client, StreamingInputGuardrailWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await client.start_workflow(
                StreamingInputGuardrailWorkflow.run,
                GuardrailRun(sibling=sibling),
                id=workflow_id,
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=50),
            )
            published = await asyncio.wait_for(
                collect_until_the_end(client, workflow_id), timeout=20.0
            )
            await handle.signal(StreamingInputGuardrailWorkflow.finish)
            result = await handle.result()

    assert result == "refused"
    published_types = [e.type for e in published]
    assert "response.completed" not in published_types, published_types
    last = published[-1]
    assert isinstance(last, ResponseErrorEvent)
    assert last.code == "cancelled"
    assert last.param == "resp_held"
    assert model.cancelled
    assert model.attempts == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True], ids=["alone", "sibling-cleaning-up"])
async def test_streaming_input_guardrail_known_trip_skips_the_model(
    client: Client, sibling: bool
):
    """When a parallel input guardrail has already tripped as the model is called, the
    streaming activity is not scheduled, even while other guardrails are still cleaning
    up, and a ``ModelSettings.retry`` policy is not asked about the trip."""
    model = HoldingStreamingModel()
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=3),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingInputGuardrailWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await client.start_workflow(
                StreamingInputGuardrailWorkflow.run,
                GuardrailRun(
                    sibling=sibling, delay_model=True, retry=True, hold_open=False
                ),
                id=f"openai-streaming-known-trip-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=50),
            )
            result = await handle.result()
            scheduled = await streaming_activity_count(handle)

    assert result == "refused"
    assert scheduled == 0
    assert model.attempts == []


def delay_stream_publishing(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Hold every stream publish signal until ``seconds`` after the first one is sent."""
    signal = WorkflowHandle.signal
    deadline: float | None = None

    async def delayed_signal(
        self: WorkflowHandle[Any, Any], name: Any, *args: Any, **kwargs: Any
    ) -> None:
        nonlocal deadline
        if name == "__temporal_workflow_stream_publish":
            loop = asyncio.get_running_loop()
            if deadline is None:
                deadline = loop.time() + seconds
            await asyncio.sleep(max(0.0, deadline - loop.time()))
        await signal(self, name, *args, **kwargs)

    monkeypatch.setattr(WorkflowHandle, "signal", delayed_signal)


def clean_up_first_publish_slowly(
    monkeypatch: pytest.MonkeyPatch, seconds: float
) -> None:
    """Hold the first stream publish signal until it is cancelled, then take ``seconds``
    to clean up before it raises."""
    signal = WorkflowHandle.signal
    first = True

    async def slow_cleanup_signal(
        self: WorkflowHandle[Any, Any], name: Any, *args: Any, **kwargs: Any
    ) -> None:
        nonlocal first
        if name == "__temporal_workflow_stream_publish" and first:
            first = False
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(seconds)
                raise
        await signal(self, name, *args, **kwargs)

    monkeypatch.setattr(WorkflowHandle, "signal", slow_cleanup_signal)


def stop_heartbeats_slowly(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Make stopping the activity's heartbeats take ``seconds``, still heartbeating
    meanwhile so that a cancel reaches the activity."""
    heartbeat_every = _heartbeat_decorator._heartbeat_every

    async def slow_to_stop(delay: float) -> None:
        try:
            await heartbeat_every(delay)
        except asyncio.CancelledError:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + seconds
            while loop.time() < deadline:
                activity.heartbeat()
                await asyncio.sleep(0.5)
            raise

    monkeypatch.setattr(_heartbeat_decorator, "_heartbeat_every", slow_to_stop)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_cached_workflows", [1000, 0], ids=["cached", "uncached"])
@pytest.mark.parametrize(
    "cancelled_while",
    ["streaming", "publishing", "stopping-the-flusher", "stopping-the-heartbeats"],
    ids=["streaming", "publishing", "stopping-the-flusher", "stopping-the-heartbeats"],
)
async def test_streaming_input_guardrail_trip_waits_for_the_error_event(
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
    max_cached_workflows: int,
    cancelled_while: str,
):
    """With ``WAIT_CANCELLATION_COMPLETED``, a workflow that returns right after the trip
    still has the error event at the end of its stream, and the Worker shuts down after
    the cancel, with or without a Workflow cache. That holds whether the cancel reaches
    the activity while the model streams or after the model finished, while the activity
    still publishes its events, stops the stream's background flusher or stops its
    heartbeats."""
    model: StreamingTestModel
    if cancelled_while == "streaming":
        model = HoldingStreamingModel()
    elif cancelled_while == "publishing":
        # The model finishes at once, but the topic gets nothing for 8 s, so the cancel
        # arrives while the activity is still publishing.
        model = StreamingTestModel()
        delay_stream_publishing(monkeypatch, 8)
    elif cancelled_while == "stopping-the-flusher":
        # The background flusher's first publish hangs. The model finishes after
        # 0.3 s, and stopping the flusher takes 8 s, so the cancel arrives while the
        # stream's context manager waits for the flusher.
        model = HoldingStreamingModel(hold=0.3)
        clean_up_first_publish_slowly(monkeypatch, 8)
    else:
        # The model finishes after 0.3 s and its events are published, but stopping
        # the heartbeats takes 8 s, so the cancel arrives while the activity waits for
        # its heartbeat task.
        model = HoldingStreamingModel(hold=0.3)
        stop_heartbeats_slowly(monkeypatch, 8)
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=3),
            streaming_topic="events",
            cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
        ),
    ) as env:
        client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-guardrail-wait-{uuid.uuid4()}"
        async with new_worker(
            client,
            StreamingInputGuardrailWorkflow,
            max_cached_workflows=max_cached_workflows,
        ) as worker:
            result = await client.execute_workflow(
                StreamingInputGuardrailWorkflow.run,
                GuardrailRun(hold_open=False),
                id=workflow_id,
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            stream = WorkflowStreamClient.create(client, workflow_id)
            offset = await stream.get_offset()
            last: TResponseStreamEvent | None = None
            async for item in stream.subscribe(
                ["events"],
                from_offset=offset - 1,
                result_type=TResponseStreamEvent,  # type: ignore[arg-type,call-overload]
            ):
                last = item.data
                break

    assert result == "refused"
    assert isinstance(last, ResponseErrorEvent)
    assert last.code == "cancelled"
    if cancelled_while == "streaming":
        # The model held after its first delta and was cancelled, so the stream holds
        # that delta and the error event.
        assert isinstance(model, HoldingStreamingModel)
        assert model.cancelled
        assert offset == 2
    else:
        # Two deltas, response.completed, and the error event.
        if isinstance(model, HoldingStreamingModel):
            assert not model.cancelled
        assert offset == 4


@pytest.mark.asyncio
async def test_streaming_worker_shutdown_publishes_no_error_event(client: Client):
    """A Worker shutdown cancels the streaming activity, but its retry can still answer,
    so subscribers get no error event before the retry's events."""
    model = HoldingStreamingModel()
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=3),
            streaming_topic="events",
        ),
    ) as env:
        client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-shutdown-{uuid.uuid4()}"
        task_queue = str(uuid.uuid4())

        # Only one Worker per task queue can be registered in a process at a time.
        async with new_worker(
            client,
            StreamingInputGuardrailWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            handle = await client.start_workflow(
                StreamingInputGuardrailWorkflow.run,
                GuardrailRun(trip=False),
                id=workflow_id,
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=50),
            )
            published: list[TResponseStreamEvent] = []
            collect_task = asyncio.create_task(
                collect_until_the_end(client, workflow_id, published)
            )

            async def first_delta_read() -> None:
                assert published

            # Shut the Worker down once the subscriber has the first attempt's delta.
            await assert_eventually(first_delta_read, timeout=timedelta(seconds=20))
        async with new_worker(
            client,
            StreamingInputGuardrailWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            await asyncio.wait_for(collect_task, timeout=30.0)
            await handle.signal(StreamingInputGuardrailWorkflow.finish)
            result = await handle.result()

    assert result == "Hello world!"
    assert model.attempts == [1, 2]
    assert [e.type for e in published] == [
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.completed",
    ]


class LargeDeltaStreamingModel(StreamingTestModel):
    """Streams many small deltas whose uncompacted event list exceeds Temporal's 2 MiB limit."""

    def __init__(
        self,
        *,
        delta_count: int = 13_000,
        chunk: str = "tokens",
        pause_every: int = 2_000,
    ) -> None:
        self.delta_count = delta_count
        self.chunk = chunk
        self.pause_every = pause_every
        self.full_text = chunk * delta_count
        self.calls = 0

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        self.calls += 1
        for seq in range(self.delta_count):
            # Include a 16-char obfuscation field matching real OpenAI Responses
            # deltas (retained via extra="allow"), pushing the uncompacted
            # 13,000-delta list to ~2.39 MB (above Temporal's 2 MiB limit).
            yield ResponseTextDeltaEvent.model_validate(
                {
                    "content_index": 0,
                    "delta": self.chunk,
                    "item_id": "item1",
                    "output_index": 0,
                    "sequence_number": seq,
                    "type": "response.output_text.delta",
                    "logprobs": [],
                    "obfuscation": "0123456789abcdef",
                }
            )
            if self.pause_every and (seq + 1) % self.pause_every == 0:
                await asyncio.sleep(0.06)

        response = Response(
            id="resp_large",
            created_at=0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="test",
            object="response",
            output=[
                ResponseOutputMessage(
                    id="item1",
                    content=[
                        ResponseOutputText(
                            text=self.full_text,
                            annotations=[],
                            type="output_text",
                            logprobs=[],
                        )
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            ],
            parallel_tool_calls=False,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
            usage=ResponseUsage(
                input_tokens=10,
                input_tokens_details=InputTokensDetails(
                    cached_tokens=0, cache_write_tokens=0
                ),
                output_tokens=self.delta_count,
                output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
                total_tokens=10 + self.delta_count,
            ),
        )
        yield ResponseCompletedEvent(
            response=response,
            sequence_number=self.delta_count,
            type="response.completed",
        )


class EmptyCompletedOutputStreamingModel(StreamingTestModel):
    """Emits output via response.output_item.done and leaves response.completed.output empty."""

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta="Hello ",
            item_id="item1",
            output_index=0,
            sequence_number=0,
            type="response.output_text.delta",
            logprobs=[],
        )
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta="world!",
            item_id="item1",
            output_index=0,
            sequence_number=1,
            type="response.output_text.delta",
            logprobs=[],
        )
        message = ResponseOutputMessage(
            id="item1",
            content=[
                ResponseOutputText(
                    text="Hello world!",
                    annotations=[],
                    type="output_text",
                    logprobs=[],
                )
            ],
            role="assistant",
            status="completed",
            type="message",
        )
        yield ResponseOutputItemDoneEvent(
            item=message,
            output_index=0,
            sequence_number=2,
            type="response.output_item.done",
        )
        response = Response(
            id="resp_empty_output",
            created_at=0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="test",
            object="response",
            output=[],
            parallel_tool_calls=False,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
        )
        yield ResponseCompletedEvent(
            response=response,
            sequence_number=3,
            type="response.completed",
        )


class IncompleteStreamingModel(StreamingTestModel):
    """Emits text deltas followed by a response.incomplete terminal event."""

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        yield ResponseTextDeltaEvent(
            content_index=0,
            delta="Partial ",
            item_id="item1",
            output_index=0,
            sequence_number=0,
            type="response.output_text.delta",
            logprobs=[],
        )
        response = Response(
            id="resp_incomplete",
            created_at=0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="test",
            object="response",
            output=[],
            parallel_tool_calls=False,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="incomplete",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
        )
        yield ResponseIncompleteEvent(
            response=response,
            sequence_number=1,
            type="response.incomplete",
        )


@pytest.mark.asyncio
async def test_streaming_return_terminal_events_only_large_answer(client: Client):
    """A 13,000-delta (78 KB) stream with OpenAI's obfuscation field exceeds
    Temporal's 2 MiB activity result limit in default mode (PayloadsTooLarge),
    but completes in one attempt with streaming_return_terminal_events_only=True
    while still publishing every raw delta live to the topic."""
    default_model = LargeDeltaStreamingModel(delta_count=13_000, chunk="tokens")
    async with AgentEnvironment(
        model=default_model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            retry_policy=RetryPolicy(maximum_attempts=1),
            streaming_topic="events",
            streaming_batch_interval=timedelta(milliseconds=50),
        ),
    ) as env:
        default_client = env.applied_on_client(client)
        async with new_worker(
            default_client, StreamingOpenAIWorkflow, max_cached_workflows=0
        ) as worker:
            with pytest.raises(WorkflowFailureError) as exc_info:
                await default_client.execute_workflow(
                    StreamingOpenAIWorkflow.run,
                    "Write a long answer",
                    id=f"openai-streaming-default-large-{uuid.uuid4()}",
                    task_queue=worker.task_queue,
                    execution_timeout=timedelta(seconds=30),
                )
    assert default_model.calls == 1
    assert isinstance(exc_info.value.cause, ActivityError)
    assert isinstance(exc_info.value.cause.cause, ApplicationError)
    assert exc_info.value.cause.cause.type == "PayloadsTooLarge"

    model = LargeDeltaStreamingModel(delta_count=13_000, chunk="tokens")
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
            streaming_batch_interval=timedelta(milliseconds=50),
            streaming_return_terminal_events_only=True,
        ),
    ) as env:
        compact_client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-compact-large-{uuid.uuid4()}"

        async with new_worker(
            compact_client, StreamingOpenAIWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await compact_client.start_workflow(
                StreamingOpenAIWorkflow.run,
                "Write a long answer",
                id=workflow_id,
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )

            stream = WorkflowStreamClient.create(compact_client, workflow_id)
            published: list[TResponseStreamEvent] = []

            async def collect_events() -> None:
                async for item in stream.subscribe(
                    ["events"],
                    from_offset=0,
                    result_type=TResponseStreamEvent,  # type: ignore[arg-type,call-overload]
                    poll_cooldown=timedelta(milliseconds=50),
                ):
                    published.append(item.data)
                    if item.data.type == "response.completed":
                        break

            collect_task = asyncio.create_task(collect_events())
            result = await handle.result()
            await asyncio.wait_for(collect_task, timeout=20.0)
            workflow_event_types = await handle.query(
                StreamingOpenAIWorkflow.get_workflow_event_types
            )
            history = await handle.fetch_history()

    assert model.calls == 1
    assert result == model.full_text
    assert workflow_event_types == ["response.completed"]

    [completed_payload] = [
        ev.activity_task_completed_event_attributes.result.payloads[0].data
        for ev in history.events
        if ev.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_COMPLETED
    ]
    assert len(completed_payload) < 100 * 1024
    assert [e["type"] for e in json.loads(completed_payload)] == ["response.completed"]

    delta_events = [e for e in published if e.type == "response.output_text.delta"]
    assert len(delta_events) == 13_000
    assert "".join(e.delta for e in delta_events) == model.full_text


@pytest.mark.asyncio
async def test_streaming_return_terminal_events_only_empty_output_fallback(
    client: Client,
):
    """When a completed response omits output, response.output_item.done events
    are preserved in the compacted activity result while deltas are dropped."""
    async with AgentEnvironment(
        model=EmptyCompletedOutputStreamingModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
            streaming_return_terminal_events_only=True,
        ),
    ) as env:
        client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-compact-fallback-{uuid.uuid4()}"

        async with new_worker(
            client, StreamingOpenAIWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await client.start_workflow(
                StreamingOpenAIWorkflow.run,
                "Hello",
                id=workflow_id,
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            stream = WorkflowStreamClient.create(client, workflow_id)
            published: list[TResponseStreamEvent] = []

            async def collect_events() -> None:
                async for item in stream.subscribe(
                    ["events"],
                    from_offset=0,
                    result_type=TResponseStreamEvent,  # type: ignore[arg-type,call-overload]
                    poll_cooldown=timedelta(milliseconds=50),
                ):
                    published.append(item.data)
                    if item.data.type == "response.completed":
                        break

            collect_task = asyncio.create_task(collect_events())
            result = await handle.result()
            await asyncio.wait_for(collect_task, timeout=10.0)
            workflow_event_types = await handle.query(
                StreamingOpenAIWorkflow.get_workflow_event_types
            )

    assert result == "Hello world!"
    assert workflow_event_types == ["response.output_item.done", "response.completed"]
    assert [e.type for e in published] == [
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_item.done",
        "response.completed",
    ]


class TrailingItemDoneToolStreamingModel(StreamingTestModel):
    """Emits an empty response.completed before a trailing response.output_item.done tool call."""

    def __init__(self) -> None:
        self.calls = 0

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        **kwargs: Any,
    ) -> AsyncIterator[TResponseStreamEvent]:
        self.calls += 1
        async for event in super().stream_response(
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            **kwargs,
        ):
            if self.calls == 1 and isinstance(event, ResponseCompletedEvent):
                yield event.model_copy(
                    update={
                        "response": event.response.model_copy(update={"output": []}),
                    }
                )
                yield ResponseOutputItemDoneEvent(
                    item=ResponseFunctionToolCall(
                        arguments='{"a":2,"b":3}',
                        call_id="call-add",
                        name="add",
                        type="function_call",
                        id="item-add",
                        status="completed",
                    ),
                    output_index=0,
                    sequence_number=event.sequence_number + 1,
                    type="response.output_item.done",
                )
                continue
            yield event


@pytest.mark.parametrize("terminal_only", [False, True], ids=["full", "compact"])
async def test_streaming_return_terminal_events_only_preserves_event_order(
    client: Client, terminal_only: bool
):
    """A response.output_item.done emitted after an empty response.completed must
    not be reordered ahead of the completion and trigger tool execution."""
    model = TrailingItemDoneToolStreamingModel()
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
            streaming_return_terminal_events_only=terminal_only,
        ),
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(
            client, StreamingSyncToolWorkflow, max_cached_workflows=0
        ) as worker:
            outputs = await client.execute_workflow(
                StreamingSyncToolWorkflow.run,
                "Add 2 and 3",
                id=f"openai-streaming-trailing-item-done-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )

    assert outputs == []
    assert model.calls == 1


@pytest.mark.asyncio
async def test_streaming_return_terminal_events_only_preserves_incomplete_and_cancel_sequence(
    client: Client,
):
    """Terminal non-completed events (response.incomplete) still propagate to the
    Agents runner, and guardrail-cancelled streams keep the published event count
    as the cancellation event's sequence_number."""
    async with AgentEnvironment(
        model=IncompleteStreamingModel(),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            streaming_topic="events",
            streaming_return_terminal_events_only=True,
        ),
    ) as env:
        env_client = env.applied_on_client(client)
        async with new_worker(
            env_client,
            StreamingOpenAIWorkflow,
            max_cached_workflows=0,
            workflow_failure_exception_types=[ModelBehaviorError],
        ) as worker:
            with pytest.raises(WorkflowFailureError) as exc_info:
                await env_client.execute_workflow(
                    StreamingOpenAIWorkflow.run,
                    "Hello",
                    id=f"openai-streaming-compact-incomplete-{uuid.uuid4()}",
                    task_queue=worker.task_queue,
                    execution_timeout=timedelta(seconds=30),
                )
            assert "incomplete" in str(exc_info.value.cause).lower()

    model = HoldingStreamingModel()
    async with AgentEnvironment(
        model=model,
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=3),
            cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
            streaming_topic="events",
            streaming_return_terminal_events_only=True,
        ),
    ) as env:
        env_client = env.applied_on_client(client)
        workflow_id = f"openai-streaming-compact-cancel-{uuid.uuid4()}"
        async with new_worker(
            env_client, StreamingInputGuardrailWorkflow, max_cached_workflows=0
        ) as worker:
            result = await env_client.execute_workflow(
                StreamingInputGuardrailWorkflow.run,
                GuardrailRun(trip=True, hold_open=False),
                id=workflow_id,
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            stream = WorkflowStreamClient.create(env_client, workflow_id)
            offset = await stream.get_offset()
            last: TResponseStreamEvent | None = None
            async for item in stream.subscribe(
                ["events"],
                from_offset=offset - 1,
                result_type=TResponseStreamEvent,  # type: ignore[arg-type,call-overload]
            ):
                last = item.data
                break

    assert result == "refused"
    assert isinstance(last, ResponseErrorEvent)
    assert last.code == "cancelled"
    # One delta was published before cancellation, so the cancel event takes sequence_number=1.
    assert last.sequence_number == 1
