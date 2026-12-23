"""Values crossing the Activity boundary, and cancellation reaching the model call."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import pytest
from locus.agent import Agent
from locus.core.events import ModelChunkEvent
from locus.core.messages import Message, Role, ToolCall
from locus.hooks import ExternalHooks, HookCommand, HookConfig
from locus.models.base import ModelResponse
from locus.tools.context import ToolContext
from locus.tools.decorator import tool
from locus.tools.output import ToolOutput
from pydantic import BaseModel

from temporalio import activity, workflow
from temporalio.client import Client, WorkflowFailureError
from temporalio.converter import DataConverter
from temporalio.exceptions import ApplicationError, CancelledError
from temporalio.locus import (
    LocusPayloadConverter,
    LocusPlugin,
    TemporalModel,
    activity_as_tool,
)
from temporalio.worker import Worker

ARGUMENTS: dict[str, Any] = {
    "order": {"id": "ORD-1", "lines": [{"sku": "α-β", "qty": 2, "price": 9.5}]},
    "note": 'café ☕ "quoted"\nnew line',
    "flags": [True, False, None],
}


class RecordingModel:
    """Records what reaches the worker, and returns a reply with every field set."""

    def __init__(self) -> None:
        self.seen_options: list[dict[str, Any]] = []
        self.seen_tools: list[list[dict[str, Any]] | None] = []
        self.seen_messages: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.seen_options.append(kwargs)
        self.seen_tools.append(tools)
        self.seen_messages.append(messages)
        if not [m for m in messages if m.role == Role.TOOL]:
            return ModelResponse(
                message=Message.assistant(
                    content=None,
                    tool_calls=[
                        ToolCall(id="call_1", name="record", arguments=ARGUMENTS)
                    ],
                ),
                usage={"prompt_tokens": 11, "completion_tokens": 7},
                stop_reason="tool_calls",
                reasoning="think ∴ act",
                provider_state={"previous_response_id": "resp_1"},
            )
        return ModelResponse(
            message=Message.assistant(content="ok"), stop_reason="stop"
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelChunkEvent]:
        response = await self.complete(messages, tools, **kwargs)
        yield ModelChunkEvent(content=response.message.content, done=True)


RECORDED: list[dict[str, Any]] = []


@activity.defn
async def record(order: dict[str, Any], note: str, flags: list[bool | None]) -> str:
    """Record an order."""
    RECORDED.append({"order": order, "note": note, "flags": flags})
    return "recorded"


def _client(client: Client, model: Any) -> Client:
    config = client.config()
    config["plugins"] = [LocusPlugin(models={"m": lambda: model})]
    return Client(**config)


@workflow.defn
class RecordWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
            tools=[
                activity_as_tool(record, start_to_close_timeout=timedelta(seconds=30))
            ],
            system_prompt="système ✓",
        )
        result = await agent.arun(
            prompt,
            model_kwargs={"top_p": 0.5, "stop": ["END"], "extra_body": {"seed": 7}},
        )
        return result.message or ""


async def test_values_survive_the_payload_converter(client: Client) -> None:
    model = RecordingModel()
    RECORDED.clear()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(
        client, task_queue=task_queue, workflows=[RecordWorkflow], activities=[record]
    ):
        result = await client.execute_workflow(
            RecordWorkflow.run,
            "enregistre ✓",
            id=f"record-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    assert result == "ok"
    # The model's tool-call arguments reach the tool Activity unchanged.
    assert RECORDED == [ARGUMENTS]
    # The agent's model options reach the worker's model unchanged.
    for options in model.seen_options:
        assert options["top_p"] == 0.5
        assert options["stop"] == ["END"]
        assert options["extra_body"] == {"seed": 7}
    # The tool's schema reaches the model, named after the Activity.
    first_tools = model.seen_tools[0]
    assert first_tools is not None
    assert [t["function"]["name"] for t in first_tools] == ["record"]
    assert set(first_tools[0]["function"]["parameters"]["properties"]) == {
        "order",
        "note",
        "flags",
    }
    # The second call's messages are typed Locus messages carrying the first reply.
    second = model.seen_messages[1]
    assert all(isinstance(m, Message) for m in second)
    assert second[0].content == "système ✓"
    assert second[1].content == "enregistre ✓"
    assistant = next(m for m in second if m.role == Role.ASSISTANT)
    assert assistant.tool_calls[0].arguments == ARGUMENTS
    assert next(m for m in second if m.role == Role.TOOL).content == "recorded"


@workflow.defn
class BadOptionWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
        )
        result = await agent.arun(prompt, model_kwargs={"on_token": lambda token: None})
        return result.message or ""


async def test_unserializable_model_option_fails_the_run_clearly(
    client: Client,
) -> None:
    model = RecordingModel()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(client, task_queue=task_queue, workflows=[BadOptionWorkflow]):
        with pytest.raises(WorkflowFailureError) as raised:
            await client.execute_workflow(
                BadOptionWorkflow.run,
                "hello",
                id=f"bad-option-{uuid.uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=20),
            )
    cause = raised.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "LocusUnserializableModelOption"
    assert model.seen_options == []


LOSSY_OPTIONS: dict[str, dict[str, Any]] = {
    "date": {"since": datetime.date(2026, 1, 2)},
    "bytes": {"extra_body": {"blob": b"abc"}},
    "tuple": {"stop": ("END",)},
    "int key": {"logit_bias": {50256: -100}},
    "infinity": {"extra_body": {"limits": [1.0, float("inf")]}},
    "nan": {"temperature_floor": float("nan")},
}


@workflow.defn
class LossyOptionWorkflow:
    @workflow.run
    async def run(self, case: str) -> str:
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
        )
        result = await agent.arun("hello", model_kwargs=LOSSY_OPTIONS[case])
        return result.message or ""


@pytest.mark.parametrize("case", sorted(LOSSY_OPTIONS))
async def test_model_option_the_converter_would_change_fails_the_run(
    client: Client, case: str
) -> None:
    model = RecordingModel()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(client, task_queue=task_queue, workflows=[LossyOptionWorkflow]):
        with pytest.raises(WorkflowFailureError) as raised:
            await client.execute_workflow(
                LossyOptionWorkflow.run,
                case,
                id=f"lossy-option-{uuid.uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=20),
            )
    cause = raised.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "LocusUnserializableModelOption"
    assert "would arrive as" in cause.message
    # The model Activity was never scheduled.
    assert model.seen_options == []


class Refund(BaseModel):
    """Defined in this module, which uses ``from __future__ import annotations``."""

    order_id: str
    amount: float


REFUNDS: list[Any] = []
STRUCTURED = {"order": {"id": "ORD-1", "état": "refusé ✗"}, "codes": [1, 2.5, None]}
BLOCKS = [{"type": "image", "data": "aGk=", "mimeType": "image/png"}]


@activity.defn
async def refund(request: Refund, reason: str = "none") -> ToolOutput:
    """Refund an order."""
    REFUNDS.append((request, reason))
    return ToolOutput(
        "card declined",
        structured_content=STRUCTURED,
        content_blocks=BLOCKS,
        is_error=True,
    )


class RefundModel:
    """Calls ``refund`` once, then answers."""

    def __init__(self) -> None:
        self.seen_messages: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        del tools, kwargs
        self.seen_messages.append(messages)
        if not [m for m in messages if m.role == Role.TOOL]:
            return ModelResponse(
                message=Message.assistant(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="refund",
                            arguments={"request": {"order_id": "ORD-1", "amount": 9.5}},
                        )
                    ],
                ),
                stop_reason="tool_calls",
            )
        return ModelResponse(
            message=Message.assistant(content="done"), stop_reason="stop"
        )


@workflow.defn
class RefundWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> dict[str, Any]:
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
            tools=[
                activity_as_tool(refund, start_to_close_timeout=timedelta(seconds=30))
            ],
        )
        completed: list[dict[str, Any]] = []
        async for event in agent.run(prompt):
            if type(event).__name__ == "ToolCompleteEvent":
                completed.append(
                    {
                        "error": getattr(event, "error", None),
                        "structured_content": getattr(
                            event, "structured_content", None
                        ),
                        "content_blocks": getattr(event, "content_blocks", None),
                    }
                )
        return {"completed": completed}


def test_activity_tool_resolves_annotations_in_the_activity_module() -> None:
    tool = activity_as_tool(refund, start_to_close_timeout=timedelta(seconds=30))
    properties = tool.parameters["properties"]
    assert set(properties) == {"request", "reason"}
    assert set(properties["request"]["properties"]) == {"order_id", "amount"}
    assert tool.parameters["required"] == ["request"]


async def test_tool_output_keeps_its_fields_across_the_activity(
    client: Client,
) -> None:
    model = RefundModel()
    REFUNDS.clear()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(
        client, task_queue=task_queue, workflows=[RefundWorkflow], activities=[refund]
    ):
        result = await client.execute_workflow(
            RefundWorkflow.run,
            "refund ORD-1",
            id=f"refund-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    # The Activity got the model its signature declares, built from the call.
    assert REFUNDS == [(Refund(order_id="ORD-1", amount=9.5), "none")]
    # Locus recorded the returned failure as a failed call, with its data.
    assert result["completed"] == [
        {
            "error": "card declined",
            "structured_content": STRUCTURED,
            "content_blocks": BLOCKS,
        }
    ]
    # And told the model the call failed.
    tool_message = next(m for m in model.seen_messages[1] if m.role == Role.TOOL)
    assert tool_message.content == "Error: card declined"


def test_plain_tool_output_stays_a_json_string() -> None:
    converter = DataConverter(
        payload_converter_class=LocusPayloadConverter
    ).payload_converter
    [plain] = converter.to_payloads([ToolOutput("ok")])
    assert plain.metadata["encoding"] == b"json/plain"
    [rich] = converter.to_payloads([ToolOutput("ok", structured_content={"a": 1})])
    assert rich.metadata["encoding"] == b"json/locus-tool-output"
    [back] = converter.from_payloads([rich])
    assert isinstance(back, ToolOutput)
    assert (back.text, back.structured_content, back.is_error) == (
        "ok",
        {"a": 1},
        False,
    )


@dataclasses.dataclass
class Found:
    items: list[str]

    def __str__(self) -> str:
        return f"Found {len(self.items)} items"


class Stock(BaseModel):
    sku: str
    count: int


@activity.defn
async def find(query: str) -> Found:
    """Find items."""
    return Found(items=[query, "b", "c"])


@activity.defn
async def stock(sku: str) -> Stock:
    """Count stock."""
    return Stock(sku=sku, count=3)


@activity.defn
async def with_context(query: str, context: ToolContext) -> str:
    """Read the run's context."""
    del context
    return query


@activity.defn
async def with_typed_context(query: str, run: ToolContext | None = None) -> str:
    """Read the run's context."""
    del run
    return query


class TwoToolModel:
    """Calls ``find`` and ``stock``, then answers."""

    def __init__(self) -> None:
        self.seen_messages: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        del tools, kwargs
        self.seen_messages.append(messages)
        if not [m for m in messages if m.role == Role.TOOL]:
            return ModelResponse(
                message=Message.assistant(
                    content=None,
                    tool_calls=[
                        ToolCall(id="call_1", name="find", arguments={"query": "a"}),
                        ToolCall(id="call_2", name="stock", arguments={"sku": "S1"}),
                    ],
                ),
                stop_reason="tool_calls",
            )
        return ModelResponse(
            message=Message.assistant(content="done"), stop_reason="stop"
        )


@workflow.defn
class TypedResultWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
            tools=[
                activity_as_tool(find, start_to_close_timeout=timedelta(seconds=30)),
                activity_as_tool(stock, start_to_close_timeout=timedelta(seconds=30)),
            ],
        )
        return (await agent.arun(prompt)).message or ""


async def test_activity_tool_result_is_decoded_as_its_declared_type(
    client: Client,
) -> None:
    model = TwoToolModel()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[TypedResultWorkflow],
        activities=[find, stock],
    ):
        await client.execute_workflow(
            TypedResultWorkflow.run,
            "look",
            id=f"typed-result-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    # Locus formatted the objects the Activities returned, as it does for a
    # ``@tool``: ``str()`` of the dataclass, the model's JSON.
    results = {
        m.tool_call_id: m.content for m in model.seen_messages[1] if m.role == Role.TOOL
    }
    assert results == {
        "call_1": "Found 3 items",
        "call_2": Stock(sku="S1", count=3).model_dump_json(),
    }


@pytest.mark.parametrize("fn", [with_context, with_typed_context])
def test_activity_tool_refuses_a_tool_context_parameter(fn: Any) -> None:
    with pytest.raises(ValueError, match="ToolContext"):
        activity_as_tool(fn, start_to_close_timeout=timedelta(seconds=30))


class StatefulModel(RecordingModel):
    """Says the provider keeps the conversation, as ``OCIResponsesModel`` can."""

    server_stateful = True


async def test_stateful_model_fails_the_run_before_it_is_called(
    client: Client,
) -> None:
    model = StatefulModel()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(client, task_queue=task_queue, workflows=[RefundWorkflow]):
        with pytest.raises(WorkflowFailureError) as raised:
            await client.execute_workflow(
                RefundWorkflow.run,
                "hello",
                id=f"stateful-{uuid.uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=20),
            )
    types = []
    cause: BaseException | None = raised.value.cause
    while cause is not None:
        if isinstance(cause, ApplicationError):
            types.append(cause.type)
        cause = cause.__cause__
    assert "LocusStatefulModel" in types
    assert model.seen_options == []


@tool(sandbox=True)
def boxed(request: dict[str, Any]) -> str:
    """Refund an order in a sandbox."""
    del request
    return "ran"


@workflow.defn
class SandboxedToolWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[str | None]:
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
            tools=[boxed.model_copy(update={"name": "refund"})],
        )
        return [
            getattr(event, "error", None)
            async for event in agent.run(prompt)
            if type(event).__name__ == "ToolCompleteEvent"
        ]


async def test_sandboxed_tool_is_refused_with_a_tool_error(client: Client) -> None:
    client = _client(client, RefundModel())
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(client, task_queue=task_queue, workflows=[SandboxedToolWorkflow]):
        errors = await client.execute_workflow(
            SandboxedToolWorkflow.run,
            "hello",
            id=f"sandboxed-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=20),
        )
    assert len(errors) == 1
    error = errors[0] or ""
    assert "is sandboxed" in error
    assert "activity_as_tool" in error


@workflow.defn
class ExternalHooksWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        hooks = ExternalHooks(
            HookConfig(
                hooks={"PreToolUse": (HookCommand(type="command", target="true"),)}
            )
        )
        agent = Agent(
            model=TemporalModel("m", start_to_close_timeout=timedelta(seconds=30)),
            hooks=[hooks],
        )
        return (await agent.arun(prompt)).message


async def test_external_hooks_fail_the_run_before_the_model_is_called(
    client: Client,
) -> None:
    model = RecordingModel()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(client, task_queue=task_queue, workflows=[ExternalHooksWorkflow]):
        with pytest.raises(WorkflowFailureError) as raised:
            await client.execute_workflow(
                ExternalHooksWorkflow.run,
                "hello",
                id=f"external-hooks-{uuid.uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=20),
            )
    types = []
    cause: BaseException | None = raised.value.cause
    while cause is not None:
        if isinstance(cause, ApplicationError):
            types.append(cause.type)
        cause = cause.__cause__
    assert "LocusExternalHooks" in types
    assert model.seen_options == []


class HangingModel:
    """Never answers; records that its call was cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        del messages, tools, kwargs
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        raise AssertionError("unreachable")

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelChunkEvent]:
        await self.complete(messages, tools, **kwargs)
        yield ModelChunkEvent(done=True)


@workflow.defn
class HangingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel(
                "m",
                start_to_close_timeout=timedelta(seconds=60),
                heartbeat_timeout=timedelta(seconds=1),
            )
        )
        return (await agent.arun(prompt)).message or ""


async def test_cancelling_the_workflow_cancels_the_running_model_call(
    client: Client,
) -> None:
    model = HangingModel()
    client = _client(client, model)
    task_queue = f"locus-{uuid.uuid4()}"
    async with Worker(client, task_queue=task_queue, workflows=[HangingWorkflow]):
        handle = await client.start_workflow(
            HangingWorkflow.run,
            "hello",
            id=f"hang-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=60),
        )
        await asyncio.wait_for(model.started.wait(), timeout=20)
        # The call outlives several heartbeat timeouts: the timer heartbeats.
        await asyncio.sleep(3)
        assert not model.cancelled.is_set()
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as raised:
            await handle.result()
        assert isinstance(raised.value.cause, CancelledError)
        # The heartbeat delivers the cancel to the model call on the worker.
        await asyncio.wait_for(model.cancelled.wait(), timeout=20)
