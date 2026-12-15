"""``agent.run(stream=True)``, the ``streaming_topic`` publisher, and the streamed record."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pytest
from agent_framework import (
    Agent,
    Annotation,
    BaseChatClient,
    ChatResponse,
    ChatResponseUpdate,
    Content,
    Message,
    ResponseStream,
    tool,
)

from temporalio import workflow
from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.contrib.workflow_streams import (
    PublishEntry,
    PublishInput,
    WorkflowStream,
    WorkflowStreamClient,
)
from temporalio.exceptions import ApplicationError
from temporalio.microsoft_agent_framework import (
    MicrosoftAgentFrameworkPlugin,
    TemporalChatClient,
    _activities,
)
from temporalio.microsoft_agent_framework._activities import (
    ChatClientActivities,
    InvokeModelStreamingInput,
)
from temporalio.microsoft_agent_framework._serde import (
    StreamRecorder,
    load_update,
    walk_contents,
)
from temporalio.microsoft_agent_framework.testing import (
    FakeChatClient,
    fake_chat_client,
    function_call_response,
    text_response,
)
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import ActivityEnvironment
from tests.helpers.microsoft_agent_framework import (
    INVOKE_MODEL_STREAMING,
    FakeWorkflowStream,
    SlowFakeChatClient,
    StatusError,
    contents_summary,
    count_scheduled_activities,
    count_signals,
    install_fake_stream,
    new_worker,
    workflow_id,
)


@dataclass
class StreamInput:
    prompt: str = "weather in Oslo?"
    topic: str | None = None
    batch_interval_ms: float = 100
    stream: bool = True


def _kinds(update: Any) -> list[str]:
    return [content.type for content in update.contents]


@workflow.defn
class StreamingWorkflow:
    def __init__(self) -> None:
        self._stream = WorkflowStream()

    @workflow.run
    async def run(self, input: StreamInput) -> dict[str, Any]:
        log: list[str] = []

        @tool
        async def get_weather(city: str) -> str:
            """Get the weather for a city."""
            log.append(city)
            return f"rainy in {city}"

        client = TemporalChatClient(
            "model",
            streaming_topic=input.topic,
            streaming_batch_interval=timedelta(milliseconds=input.batch_interval_ms),
        )
        agent = Agent(client=client, tools=[get_weather])
        updates: list[Any] = []
        if input.stream:
            stream = agent.run(input.prompt, stream=True)
            updates = [(_kinds(update), update.text) async for update in stream]
            final = await stream.get_final_response()
        else:
            final = await agent.run(input.prompt)
        return {
            "updates": updates,
            "text": final.text,
            "contents": contents_summary(final),
            "log": log,
        }


_TEXT = "Streamed answer: rainy in Oslo, bring a coat."
_SCRIPT = [
    function_call_response("get_weather", {"city": "Oslo"}, call_id="call-1"),
    text_response(_TEXT),
]


async def test_run_stream(client: Client) -> None:
    plugin = MicrosoftAgentFrameworkPlugin(
        chat_clients={"model": fake_chat_client(_SCRIPT)}
    )
    async with new_worker(client, StreamingWorkflow, plugin=plugin) as worker:
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            StreamInput(),
            id=workflow_id("stream"),
            task_queue=worker.task_queue,
        )
        result = await handle.result()
    assert result["text"] == _TEXT
    assert result["log"] == ["Oslo"]
    # The same sequence a native run yields: the call once, the result the
    # workflow produced, then the text, which the Activity records as one run.
    # Newer framework releases add one empty update after a tool round, so
    # only updates with contents are compared.
    assert [u for u in result["updates"] if u[0]] == [
        [["function_call"], ""],
        [["function_result"], ""],
        [["text"], _TEXT],
    ]
    assert result["contents"] == [
        "call:get_weather",
        "result:rainy in Oslo",
        f"text:{_TEXT}",
    ]
    assert await count_scheduled_activities(handle) == {INVOKE_MODEL_STREAMING: 2}


async def test_streaming_topic(client: Client) -> None:
    plugin = MicrosoftAgentFrameworkPlugin(
        chat_clients={"model": fake_chat_client(_SCRIPT)}
    )
    async with new_worker(client, StreamingWorkflow, plugin=plugin) as worker:
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            StreamInput(topic="events"),
            id=workflow_id("stream-topic"),
            task_queue=worker.task_queue,
        )
        stream_client = WorkflowStreamClient.create(client, handle.id)
        items = [item async for item in stream_client.subscribe(["events"])]
        result = await handle.result()
    assert all(item.topic == "events" for item in items)
    updates = [ChatResponseUpdate.from_dict(item.data) for item in items]
    # Subscribers get every provider update: the call once, then the text in
    # the 12-character chunks the scripted client streams.
    chunks = [_TEXT[i : i + 12] for i in range(0, len(_TEXT), 12)]
    assert [(_kinds(u), u.text) for u in updates] == [
        (["function_call"], ""),
        *[(["text"], chunk) for chunk in chunks],
    ]
    assert "".join(u.text for u in updates) == result["text"]


async def test_streaming_topic_without_stream(client: Client) -> None:
    plugin = MicrosoftAgentFrameworkPlugin(
        chat_clients={"model": fake_chat_client(_SCRIPT)}
    )
    async with new_worker(client, StreamingWorkflow, plugin=plugin) as worker:
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            StreamInput(topic="events", stream=False),
            id=workflow_id("stream-topic-no-stream"),
            task_queue=worker.task_queue,
        )
        stream_client = WorkflowStreamClient.create(client, handle.id)
        items = [item async for item in stream_client.subscribe(["events"])]
        result = await handle.result()
    assert result["text"] == _TEXT
    assert result["log"] == ["Oslo"]
    assert result["contents"] == [
        "call:get_weather",
        "result:rainy in Oslo",
        f"text:{_TEXT}",
    ]
    # A topic makes every call of the client a streaming Activity, so a run
    # without stream=True publishes too and no invoke_model Activity runs.
    assert await count_scheduled_activities(handle) == {INVOKE_MODEL_STREAMING: 2}
    updates = [ChatResponseUpdate.from_dict(item.data) for item in items]
    chunks = [_TEXT[i : i + 12] for i in range(0, len(_TEXT), 12)]
    assert [(_kinds(u), u.text) for u in updates] == [
        (["function_call"], ""),
        *[(["text"], chunk) for chunk in chunks],
    ]


@pytest.mark.parametrize(
    ("batch_interval_ms", "single_batch"), [(5000, True), (10, False)]
)
async def test_streaming_batch_interval(
    client: Client, batch_interval_ms: float, single_batch: bool
) -> None:
    text = "A long enough streamed answer to split into several update chunks."
    slow = SlowFakeChatClient([text], delay=0.1)
    plugin = MicrosoftAgentFrameworkPlugin(chat_clients={"model": lambda: slow})
    async with new_worker(client, StreamingWorkflow, plugin=plugin) as worker:
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            StreamInput(topic="events", batch_interval_ms=batch_interval_ms),
            id=workflow_id("stream-batch"),
            task_queue=worker.task_queue,
        )
        result = await handle.result()
    assert result["text"] == text
    # Each flushed batch is one Signal to the workflow.
    signals = await count_signals(handle)
    assert (signals == 1) is single_batch, signals


def _messages() -> list[dict[str, Any]]:
    return [Message(role="user", contents=["hi"]).to_dict()]


async def test_long_stream_record_stays_small(monkeypatch: pytest.MonkeyPatch) -> None:
    # 300k characters: the scripted client streams 25k updates of 12 characters.
    text = "word " * 60_000
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    activities = ChatClientActivities({"model": lambda: FakeChatClient([text])})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic="events"
        ),
    )
    # One text entry for the whole answer, so the Activity result is the text
    # plus one envelope, far under the 2 MiB payload limit (and the 512 KiB
    # warning), where one entry per update would have crossed 2 MiB.
    assert len(record) == 1
    assert record[0]["contents"][0]["text"] == text
    assert len(json.dumps(record)) < len(text) + 256
    assert sum(len(json.dumps(item)) for item in fake.published) > 2 * 1024 * 1024
    # The topic still received every update.
    assert len(fake.published) == -(-len(text) // 12)
    assert "".join(item["contents"][0]["text"] for item in fake.published) == text


async def test_stream_record_keeps_calls_and_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    script = [function_call_response("get_weather", {"city": "Oslo"}, call_id="call-1")]
    activities = ChatClientActivities({"model": lambda: FakeChatClient(script)})
    declared = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "w",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model",
            messages=_messages(),
            options={"tools": [declared]},
            streaming_topic="events",
        ),
    )
    # The provider layer's marked copy of the call is dropped from the record
    # and from the topic; the call itself is recorded once, without the marker.
    assert [[c["type"] for c in item["contents"]] for item in record] == [
        ["function_call"]
    ]
    assert "user_input_request" not in record[0]["contents"][0]
    assert record[0]["contents"][0]["call_id"] == "call-1"
    assert len(fake.published) == 1


@pytest.mark.parametrize(
    ("publish_error", "non_retryable"),
    [
        (
            RPCError(
                "Blob data size exceeds limit.", RPCStatusCode.INVALID_ARGUMENT, b""
            ),
            True,
        ),
        (
            RPCError(
                "grpc: received message after decompression larger than max 4194304",
                RPCStatusCode.RESOURCE_EXHAUSTED,
                b"",
            ),
            True,
        ),
        (TimeoutError("Flush retry exceeded max_retry_duration (0:10:00)."), False),
        (RPCError("connection refused", RPCStatusCode.UNAVAILABLE, b""), False),
        # RESOURCE_EXHAUSTED without the message-size text is rate limiting.
        (RPCError("rate limit exceeded", RPCStatusCode.RESOURCE_EXHAUSTED, b""), False),
    ],
    ids=["refused", "too-large", "gave-up", "unavailable", "rate-limited"],
)
async def test_stream_publish_failure_types(
    monkeypatch: pytest.MonkeyPatch, publish_error: Exception, non_retryable: bool
) -> None:
    fake = FakeWorkflowStream(publish_error)
    install_fake_stream(monkeypatch, fake)
    activities = ChatClientActivities(
        {"model": lambda: FakeChatClient(["streamed text"])}
    )
    with pytest.raises(ApplicationError) as excinfo:
        await ActivityEnvironment().run(
            activities.invoke_model_streaming,
            InvokeModelStreamingInput(
                model="model", messages=_messages(), streaming_topic="events"
            ),
        )
    assert excinfo.value.type == "MicrosoftAgentFrameworkStreamError"
    assert excinfo.value.non_retryable is non_retryable
    assert "'model'" in excinfo.value.message and "'events'" in excinfo.value.message
    assert excinfo.value.__cause__ is publish_error
    assert fake.published


class _PlainIteratorClient:
    """Returns a plain async iterator, which has no finalizer to run."""

    additional_properties: dict[str, Any] = {}

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatResponseUpdate]:
        del args, kwargs

        async def updates() -> AsyncIterator[ChatResponseUpdate]:
            yield ChatResponseUpdate(
                role="assistant", contents=[Content.from_text("streamed text")]
            )

        return updates()


async def test_streamed_call_accepts_a_plain_async_iterator() -> None:
    client: Any = _PlainIteratorClient()
    activities = ChatClientActivities({"model": lambda: client})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(model="model", messages=_messages()),
    )
    rebuilt = ChatResponse.from_updates([load_update(entry) for entry in record])
    assert rebuilt.text == "streamed text"


class _ReplaceUpdatesClient:
    """Streams updates that carry ``merge_mode="replace"``, one with a nested call."""

    additional_properties: dict[str, Any] = {}

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        del args, kwargs
        call = Content.from_function_call(
            call_id="c1", name="f", arguments="{}", merge_mode="replace"
        )
        nested = Content.from_function_call(
            call_id="c2", name="g", arguments="{}", merge_mode="replace"
        )

        async def updates() -> AsyncIterator[ChatResponseUpdate]:
            yield ChatResponseUpdate(role="assistant", contents=[call])
            yield ChatResponseUpdate(
                role="assistant",
                contents=[
                    Content.from_function_approval_request(
                        id="a1", function_call=nested
                    )
                ],
            )

        return ResponseStream(updates(), finalizer=ChatResponse.from_updates)


@pytest.mark.parametrize("topic", [None, "events"], ids=["no-topic", "with-topic"])
async def test_streamed_record_keeps_merge_modes(
    monkeypatch: pytest.MonkeyPatch, topic: str | None
) -> None:
    fake = FakeWorkflowStream()
    if topic is not None:
        install_fake_stream(monkeypatch, fake)
    client: Any = _ReplaceUpdatesClient()
    activities = ChatClientActivities({"model": lambda: client})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic=topic
        ),
    )
    # Building the response clears merge_mode on these contents in place.
    (call,), (approval,) = (entry["contents"] for entry in record)
    assert call["merge_mode"] == "replace"
    assert approval["function_call"]["merge_mode"] == "replace"
    # Clearing the modes is not a change a subscriber needs a correction for.
    assert [item["type"] for item in fake.published] == (
        [] if topic is None else ["chat_response_update"] * 2
    )


class _ReusedUpdateClient:
    """Returns a plain async iterator that reuses one update across its yields."""

    additional_properties: dict[str, Any] = {}

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[ChatResponseUpdate]:
        del args, kwargs

        async def updates() -> AsyncIterator[ChatResponseUpdate]:
            content = Content.from_text("")
            update = ChatResponseUpdate(role="assistant", contents=[content])
            for text in ("hello ", "world"):
                content.text = text
                yield update

        return updates()


@pytest.mark.parametrize("topic", [None, "events"], ids=["no-topic", "with-topic"])
async def test_streamed_record_reads_a_reused_update_at_each_yield(
    monkeypatch: pytest.MonkeyPatch, topic: str | None
) -> None:
    fake = FakeWorkflowStream()
    if topic is not None:
        install_fake_stream(monkeypatch, fake)
    client: Any = _ReusedUpdateClient()
    activities = ChatClientActivities({"model": lambda: client})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic=topic
        ),
    )
    rebuilt = ChatResponse.from_updates([load_update(entry) for entry in record])
    assert rebuilt.text == "hello world"
    if topic is not None:
        assert [item["contents"][0]["text"] for item in fake.published] == [
            "hello ",
            "world",
        ]


class _RetainedStreamClient(_ReplaceUpdatesClient):
    """Keeps the stream it returned, whose final response shares the updates' contents."""

    def __init__(self) -> None:
        self.stream: ResponseStream[ChatResponseUpdate, ChatResponse[Any]] | None = None

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        self.stream = super().get_response(*args, **kwargs)
        return self.stream


async def test_streamed_record_leaves_the_final_response_alone() -> None:
    client: Any = _RetainedStreamClient()
    activities = ChatClientActivities({"model": lambda: client})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(model="model", messages=_messages()),
    )
    assert record[0]["contents"][0]["merge_mode"] == "replace"
    native = await _ReplaceUpdatesClient().get_response().get_final_response()
    retained = await client.stream.get_final_response()
    assert [
        content.merge_mode for content in walk_contents(retained.messages[0].contents)
    ] == [content.merge_mode for content in walk_contents(native.messages[0].contents)]


class _CitingClient:
    """Streams a call, its pause copy and a cited text; the finalizer completes the citation.

    The finalizer edits the annotation in place, as the OpenAI Responses
    client does for hosted MCP search and Azure AI Search citations.
    """

    additional_properties: dict[str, Any] = {}

    def __init__(self, enrich: bool, call: bool = True) -> None:
        self.enrich = enrich
        self.call = call

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        del args, kwargs
        citation = Annotation(type="citation", url="doc_0")
        pause_copy = Content.from_function_call(call_id="c1", name="f", arguments="{}")
        pause_copy.user_input_request = True
        updates = [
            ChatResponseUpdate(
                role="assistant",
                contents=[
                    Content.from_function_call(call_id="c1", name="f", arguments="{}")
                ],
            ),
            ChatResponseUpdate(role="assistant", contents=[pause_copy]),
            ChatResponseUpdate(
                role="assistant",
                contents=[Content.from_text("see the doc", annotations=[citation])],
            ),
        ]

        async def stream() -> AsyncIterator[ChatResponseUpdate]:
            for update in updates:
                yield update

        def finalize(streamed: Sequence[ChatResponseUpdate]) -> ChatResponse[Any]:
            if self.enrich:
                citation.setdefault("additional_properties", {})["get_url"] = (
                    "https://x/0"
                )
            return ChatResponse.from_updates(streamed)

        if not self.call:
            updates = updates[2:]
        return ResponseStream(stream(), finalizer=finalize)


def _follow(items: list[Any]) -> list[ChatResponseUpdate]:
    """The README's ``follow``, over published items."""
    updates: list[ChatResponseUpdate] = []
    for data in items:
        if data["type"] == "chat_response_update_correction":
            position = len(updates) - data["count"] + data["index"]
            if position >= 0:
                updates[position] = ChatResponseUpdate.from_dict(data["update"])
            continue
        updates.append(ChatResponseUpdate.from_dict(data))
    return updates


def _citation(update: ChatResponseUpdate) -> Any:
    (content,) = update.contents
    (annotation,) = content.annotations or []
    return annotation


@pytest.mark.parametrize("enrich", [True, False], ids=["enriched", "unchanged"])
async def test_streaming_topic_corrects_updates_the_finalizer_completed(
    monkeypatch: pytest.MonkeyPatch, enrich: bool
) -> None:
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    client: Any = _CitingClient(enrich)
    activities = ChatClientActivities({"model": lambda: client})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic="events"
        ),
    )
    # The pause copy is not published, so the call published two updates and
    # the cited text is the second (index 1). The copy sent as it arrived has
    # no URL; only a finalizer that changed it brings a correction.
    updates, rest = fake.published[:2], fake.published[2:]
    assert [u["type"] for u in updates] == ["chat_response_update"] * 2
    assert "additional_properties" not in updates[1]["contents"][0]["annotations"][0]
    if enrich:
        assert [(c["type"], c["index"], c["count"]) for c in rest] == [
            ("chat_response_update_correction", 1, 2)
        ]
        assert rest[0]["update"] == record[-1]
    else:
        assert rest == []
    followed = _follow(fake.published)
    assert len(followed) == 2
    assert _citation(followed[1]).get("additional_properties", {}).get("get_url") == (
        "https://x/0" if enrich else None
    )


class _CitedFirstClient:
    """Streams ``texts``; the finalizer completes a citation on the first update."""

    additional_properties: dict[str, Any] = {}

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = texts

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        del args, kwargs
        citation = Annotation(type="citation", url="doc_0")
        updates = [
            ChatResponseUpdate(
                role="assistant",
                contents=[
                    Content.from_text(text, annotations=[citation] if not i else None)
                ],
            )
            for i, text in enumerate(self.texts)
        ]

        async def stream() -> AsyncIterator[ChatResponseUpdate]:
            for update in updates:
                yield update

        def finalize(streamed: Sequence[ChatResponseUpdate]) -> ChatResponse[Any]:
            citation.setdefault("additional_properties", {})["get_url"] = "https://x/0"
            return ChatResponse.from_updates(streamed)

        return ResponseStream(stream(), finalizer=finalize)


async def _publish_streamed_call(
    monkeypatch: pytest.MonkeyPatch,
    client: Any,
    fake: FakeWorkflowStream,
    topic: str = "events",
) -> None:
    install_fake_stream(monkeypatch, fake)
    activities = ChatClientActivities({"model": lambda: client})
    env = ActivityEnvironment()
    env.payload_converter = pydantic_data_converter.payload_converter
    await env.run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic=topic
        ),
    )


def _signal_bytes(topic: str, items: list[Any]) -> int:
    """Return the size of the stream publish Signal argument carrying ``items``."""
    converter = pydantic_data_converter.payload_converter
    entries = [
        PublishEntry(
            topic=topic,
            data=base64.b64encode(
                converter.to_payloads([item])[0].SerializeToString()
            ).decode("ascii"),
        )
        for item in items
    ]
    signal = PublishInput(items=entries, publisher_id="p" * 32, sequence=1)
    return len(converter.to_payloads([signal])[0].data)


async def test_streaming_topic_correction_skips_an_update_the_subscriber_never_got(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeWorkflowStream()
    await _publish_streamed_call(
        monkeypatch, _CitedFirstClient(["one ", "two ", "three"]), fake
    )
    assert [(i["type"], i.get("index"), i.get("count")) for i in fake.published] == [
        ("chat_response_update", None, None),
        ("chat_response_update", None, None),
        ("chat_response_update", None, None),
        ("chat_response_update_correction", 0, 3),
    ]
    # A subscriber that starts from an offset inside the call, or reads a log
    # truncated there, holds the call's last updates only.
    assert [u.text for u in _follow(fake.published[1:])] == ["two ", "three"]
    assert _follow(fake.published[3:]) == []
    assert _citation(_follow(fake.published)[0])["additional_properties"] == {
        "get_url": "https://x/0"
    }


async def test_streaming_topic_sends_corrections_after_the_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The correction repeats the whole first update. Sent with the updates
    # still buffered, it would double the batch.
    fake = FakeWorkflowStream()
    await _publish_streamed_call(
        monkeypatch, _CitedFirstClient(["one ", "two ", "three"]), fake
    )
    assert [[item["type"] for item in batch] for batch in fake.batches] == [
        ["chat_response_update"] * 3,
        ["chat_response_update_correction"],
    ]


class _ManyCitedClient:
    """Streams one cited update per text; the finalizer completes every citation."""

    additional_properties: dict[str, Any] = {}

    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = texts

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        del args, kwargs
        citations = [Annotation(type="citation", url="doc") for _ in self.texts]
        updates = [
            ChatResponseUpdate(
                role="assistant",
                contents=[Content.from_text(text, annotations=[citation])],
            )
            for text, citation in zip(self.texts, citations)
        ]

        async def stream() -> AsyncIterator[ChatResponseUpdate]:
            for update in updates:
                yield update

        def finalize(streamed: Sequence[ChatResponseUpdate]) -> ChatResponse[Any]:
            for citation in citations:
                citation.setdefault("additional_properties", {})["get_url"] = "u"
            return ChatResponse.from_updates(streamed)

        return ResponseStream(stream(), finalizer=finalize)


async def test_streaming_topic_bounds_a_batch_of_corrections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_activities, "_CORRECTION_BATCH_BYTES", 4000)
    fake = FakeWorkflowStream()
    # A correction of 1,000 characters takes about 1,800 bytes of a Signal:
    # two fit a batch, and the one of 5,000 characters is a batch of its own.
    texts = ["a" * 1000, "b" * 1000, "c" * 1000, "d" * 5000, "e" * 1000]
    await _publish_streamed_call(monkeypatch, _ManyCitedClient(texts), fake)
    corrections = [
        [item["update"]["contents"][0]["text"][0] for item in batch]
        for batch in fake.batches[1:]
    ]
    assert len(fake.batches[0]) == 5
    assert corrections == [["a", "b"], ["c"], ["d"], ["e"]]
    assert [u.text for u in _follow(fake.published)] == texts


async def test_streaming_topic_bounds_corrections_by_their_signal_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Many small corrections on a long topic name: each item's topic and
    # envelope weigh about as much as the correction itself.
    budget = 50_000
    monkeypatch.setattr(_activities, "_CORRECTION_BATCH_BYTES", budget)
    topic = "t" * 128
    fake = FakeWorkflowStream()
    texts = [f"{i} " for i in range(300)]
    await _publish_streamed_call(monkeypatch, _ManyCitedClient(texts), fake, topic)
    batches = fake.batches[1:]
    assert len(batches) > 1
    assert sum(len(batch) for batch in batches) == len(texts)
    assert max(_signal_bytes(topic, batch) for batch in batches) <= budget
    assert [u.text for u in _follow(fake.published)] == texts


async def test_streaming_topic_correction_flush_failure_is_a_stream_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = RPCError(
        "Blob data size exceeds limit.", RPCStatusCode.INVALID_ARGUMENT, b""
    )
    fake = FakeWorkflowStream(flush_error=refused)
    with pytest.raises(ApplicationError) as excinfo:
        await _publish_streamed_call(
            monkeypatch, _CitedFirstClient(["one ", "two "]), fake
        )
    assert excinfo.value.type == "MicrosoftAgentFrameworkStreamError"
    assert excinfo.value.non_retryable is True
    assert excinfo.value.__cause__ is refused
    assert fake.exits == 1


class _ReusedStreamUpdateClient:
    """Returns a ``ResponseStream`` with no finalizer that reuses one update."""

    additional_properties: dict[str, Any] = {}

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        del args, kwargs

        async def updates() -> AsyncIterator[ChatResponseUpdate]:
            content = Content.from_text("")
            update = ChatResponseUpdate(role="assistant", contents=[content])
            for text in ("hello ", "world"):
                content.text = text
                yield update

        return ResponseStream(updates())


async def test_streaming_topic_does_not_correct_an_update_reused_between_yields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The topic got "hello " and "world" as they arrived. Nothing was
    # finalized, so a correction would replace "hello " with "world".
    fake = FakeWorkflowStream()
    await _publish_streamed_call(monkeypatch, _ReusedStreamUpdateClient(), fake)
    assert [item["type"] for item in fake.published] == ["chat_response_update"] * 2
    assert "".join(u.text for u in _follow(fake.published)) == "hello world"


class _SharedContentClient:
    """Yields distinct updates that share one mutable content; no finalizer."""

    additional_properties: dict[str, Any] = {}

    def get_response(
        self, *args: Any, **kwargs: Any
    ) -> ResponseStream[ChatResponseUpdate, ChatResponse[Any]]:
        del args, kwargs

        async def updates() -> AsyncIterator[ChatResponseUpdate]:
            content = Content.from_text("")
            for text in ("hello ", "world"):
                content.text = text
                yield ChatResponseUpdate(role="assistant", contents=[content])

        return ResponseStream(updates())


async def test_streaming_topic_does_not_correct_content_shared_between_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The provider, not a finalizer, changed the first update after its
    # yield; the topic got "hello " as it streamed.
    fake = FakeWorkflowStream()
    await _publish_streamed_call(monkeypatch, _SharedContentClient(), fake)
    assert [item["type"] for item in fake.published] == ["chat_response_update"] * 2
    assert "".join(u.text for u in _follow(fake.published)) == "hello world"


async def test_streaming_topic_correction_reaches_a_subscriber(client: Client) -> None:
    citing = _CitingClient(enrich=True, call=False)
    plugin = MicrosoftAgentFrameworkPlugin(chat_clients={"model": lambda: citing})
    async with new_worker(client, StreamingWorkflow, plugin=plugin) as worker:
        handle = await client.start_workflow(
            StreamingWorkflow.run,
            StreamInput(topic="events"),
            id=workflow_id("stream-topic-correction"),
            task_queue=worker.task_queue,
        )
        stream_client = WorkflowStreamClient.create(client, handle.id)
        items = [item.data async for item in stream_client.subscribe(["events"])]
        result = await handle.result()
    assert result["text"] == "see the doc"
    assert [item["type"] for item in items] == [
        "chat_response_update",
        "chat_response_update_correction",
    ]
    (followed,) = _follow(items)
    assert _citation(followed)["additional_properties"]["get_url"] == "https://x/0"


async def test_streamed_call_without_a_topic_records_each_update_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    added: list[ChatResponseUpdate] = []
    add = StreamRecorder.add

    def counting(self: StreamRecorder, update: ChatResponseUpdate) -> Any:
        added.append(update)
        return add(self, update)

    monkeypatch.setattr(StreamRecorder, "add", counting)
    client: Any = _ReplaceUpdatesClient()
    activities = ChatClientActivities({"model": lambda: client})
    await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(model="model", messages=_messages()),
    )
    assert len(added) == 2


async def test_model_error_with_topic_stays_the_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    error = StatusError(401)
    activities = ChatClientActivities({"model": lambda: FakeChatClient([error])})
    with pytest.raises(ApplicationError) as excinfo:
        await ActivityEnvironment().run(
            activities.invoke_model_streaming,
            InvokeModelStreamingInput(
                model="model", messages=_messages(), streaming_topic="events"
            ),
        )
    # The provider error is classified as without a topic; the stream was
    # closed on the way out and nothing was published.
    assert excinfo.value.type == "StatusError" and excinfo.value.non_retryable
    assert excinfo.value.__cause__ is error
    assert fake.exits == 1
    assert fake.published == []


class _DeltaClient(BaseChatClient):
    """Streams prepared updates, with no function-invocation layer in between."""

    OTEL_PROVIDER_NAME = "delta"

    def __init__(self, updates: list[ChatResponseUpdate]) -> None:
        super().__init__()
        self._updates = updates

    def _inner_get_response(
        self,
        *,
        messages: Sequence[Message],
        stream: bool,
        options: Mapping[str, Any],
        **kwargs: Any,
    ) -> Awaitable[ChatResponse] | ResponseStream[ChatResponseUpdate, ChatResponse]:
        async def updates() -> AsyncIterator[ChatResponseUpdate]:
            for update in self._updates:
                yield update

        return ResponseStream(updates(), finalizer=ChatResponse.from_updates)


def _responses_style_deltas(full: str, chunk: int) -> list[ChatResponseUpdate]:
    # The OpenAI Responses client: one append delta per argument token, then
    # one replace update carrying the full arguments.
    extra = {"output_index": 1, "fc_id": "fc_1"}
    parts = [full[i : i + chunk] for i in range(0, len(full), chunk)]
    updates = [
        ChatResponseUpdate(
            role="assistant",
            response_id="resp_1",
            message_id="msg_1",
            contents=[
                Content.from_function_call(
                    "call_1",
                    "write_file",
                    arguments=part,
                    merge_mode="append",
                    additional_properties=dict(extra),
                )
            ],
        )
        for part in parts
    ]
    updates.append(
        ChatResponseUpdate(
            role="assistant",
            response_id="resp_1",
            message_id="msg_1",
            contents=[
                Content.from_function_call(
                    "call_1",
                    "write_file",
                    arguments=full,
                    merge_mode="replace",
                    additional_properties=dict(extra),
                )
            ],
        )
    )
    return updates


def _completions_style_deltas(full: str, chunk: int) -> list[ChatResponseUpdate]:
    # The Chat Completions client: the first chunk names the call, the
    # continuation chunks carry an empty id and the call's index.
    parts = [full[i : i + chunk] for i in range(0, len(full), chunk)]
    return [
        ChatResponseUpdate(
            role="assistant",
            response_id="chatcmpl_1",
            message_id="chatcmpl_1",
            contents=[
                Content.from_function_call(
                    "call_1" if index == 0 else "",
                    "write_file" if index == 0 else "",
                    arguments=part,
                    merge_mode="append",
                    additional_properties={"tool_call_index": 0},
                )
            ],
        )
        for index, part in enumerate(parts)
    ]


def _calls(response: ChatResponse) -> list[tuple[str | None, str | None, Any]]:
    return [
        (c.call_id, c.name, c.arguments)
        for m in response.messages
        for c in m.contents
        if c.type == "function_call"
    ]


@pytest.mark.parametrize(("style", "entries"), [("responses", 2), ("completions", 1)])
async def test_stream_record_merges_argument_deltas(
    monkeypatch: pytest.MonkeyPatch, style: str, entries: int
) -> None:
    # 100k characters of arguments in 25k deltas of 4 characters.
    full = json.dumps({"path": "a.py", "content": "x" * 99_960})
    build = (
        _responses_style_deltas if style == "responses" else _completions_style_deltas
    )
    updates = build(full, 4)
    assert len(updates) >= 24_000
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    activities = ChatClientActivities({"model": lambda: _DeltaClient(updates)})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic="events"
        ),
    )
    # One merged append entry per call (plus the Responses client's replace
    # entry): the record is the arguments plus envelopes, where one entry per
    # delta would be over 2 MiB.
    assert len(record) == entries
    assert len(json.dumps(record)) < entries * len(full) + 1024
    assert sum(len(json.dumps(item)) for item in fake.published) > 2 * 1024 * 1024
    assert len(fake.published) == len(updates)
    # The workflow rebuilds the same call from the record as from the raw deltas.
    rebuilt = ChatResponse.from_updates([load_update(entry) for entry in record])
    assert _calls(rebuilt) == _calls(ChatResponse.from_updates(updates))
    (call,) = _calls(rebuilt)
    assert call[:2] == ("call_1", "write_file")
    arguments = call[2]
    assert json.loads(arguments) if isinstance(arguments, str) else arguments


def _provider_text_deltas(
    parts: list[str], logprobs: list[list[Any]]
) -> list[ChatResponseUpdate]:
    # The OpenAI Responses client: each delta is merge_mode="append" with the
    # event's logprobs under additional_properties, then one replace update
    # with the whole text.
    updates = [
        ChatResponseUpdate(
            role="assistant",
            model="gpt-4o",
            contents=[
                Content.from_text(
                    part,
                    merge_mode="append",
                    additional_properties={"openai": {"logprobs": lp}, "logprobs": lp},
                )
            ],
        )
        for part, lp in zip(parts, logprobs, strict=True)
    ]
    updates.append(
        ChatResponseUpdate(
            role="assistant",
            model="gpt-4o",
            contents=[
                Content.from_text(
                    "".join(parts),
                    merge_mode="replace",
                    additional_properties={"openai": {"logprobs": []}, "logprobs": []},
                )
            ],
        )
    )
    return updates


@pytest.mark.parametrize("with_logprobs", [False, True], ids=["empty", "present"])
async def test_stream_record_merges_provider_text_deltas(
    monkeypatch: pytest.MonkeyPatch, with_logprobs: bool
) -> None:
    parts = [f"t{i} " for i in range(200)]
    logprobs: list[list[Any]] = [
        [{"token": part.strip(), "logprob": -0.1}] if with_logprobs else []
        for part in parts
    ]
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    updates = _provider_text_deltas(parts, logprobs)
    activities = ChatClientActivities({"model": lambda: _DeltaClient(updates)})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model", messages=_messages(), streaming_topic="events"
        ),
    )
    # One merged append entry plus the replace entry, instead of 201.
    assert len(record) == 2
    merged, replaced = (entry["contents"][0] for entry in record)
    assert merged["merge_mode"] == "append" and merged["text"] == "".join(parts)
    assert replaced["merge_mode"] == "replace"
    properties = merged.get("additional_properties") or {}
    if with_logprobs:
        # The per-delta logprobs lists are concatenated in order, in both places
        # the Responses client writes them.
        flat = [lp[0] for lp in logprobs]
        assert properties["logprobs"] == flat
        assert properties["openai"]["logprobs"] == flat
    else:
        assert "logprobs" not in properties and "openai" not in properties
    # Every delta reached the topic unchanged, and the response is the same.
    assert len(fake.published) == len(updates)
    assert all(
        item["contents"][0]["additional_properties"]["logprobs"] == lp
        for item, lp in zip(fake.published[:-1], logprobs, strict=True)
    )
    rebuilt = ChatResponse.from_updates([load_update(entry) for entry in record])
    direct = ChatResponse.from_updates(updates)
    # ChatResponse.text strips the trailing whitespace of the last delta.
    assert rebuilt.text == direct.text == "".join(parts).strip()
