"""The real ``OpenAIChatClient`` against a local HTTP server: statuses, headers, SDK retries.

This module defines no workflow, so the OpenAI SDK's import tree stays out of
the workflow sandbox.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from agent_framework import ChatResponse, ChatResponseUpdate, Message
from agent_framework.openai import OpenAIChatClient, OpenAIChatCompletionClient
from openai import AsyncOpenAI
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, Field

from temporalio.exceptions import ApplicationError
from temporalio.microsoft_agent_framework._activities import (
    ChatClientActivities,
    InvokeModelInput,
    InvokeModelStreamingInput,
)
from temporalio.microsoft_agent_framework._serde import dump_options, load_update
from temporalio.testing import ActivityEnvironment
from tests.helpers.microsoft_agent_framework import (
    FakeWorkflowStream,
    install_fake_stream,
)


class _Handler(BaseHTTPRequestHandler):
    status = 500
    extra_headers: dict[str, str] = {}
    requests: list[str] = []
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).requests.append(self.path)
        type(self).bodies.append(json.loads(raw))
        body = json.dumps(
            {"error": {"message": "nope", "type": "server_error"}}
        ).encode()
        self.send_response(type(self).status)
        for name, value in type(self).extra_headers.items():
            self.send_header(name, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


@pytest.fixture
def local_server() -> Iterator[tuple[str, type[_Handler]]]:
    handler = type(
        "Handler", (_Handler,), {"requests": [], "bodies": [], "extra_headers": {}}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", handler
    finally:
        server.shutdown()
        server.server_close()


async def test_openai_client_retries(
    local_server: tuple[str, type[_Handler]], caplog: pytest.LogCaptureFixture
) -> None:
    url, handler = local_server
    activities = ChatClientActivities(
        {
            "strict": lambda: OpenAIChatClient(
                model="gpt-4o",
                async_client=AsyncOpenAI(api_key="test", base_url=url, max_retries=0),
            ),
            "default": lambda: OpenAIChatClient(
                model="gpt-4o", api_key="test", base_url=url
            ),
        }
    )
    env = ActivityEnvironment()
    messages = [Message(role="user", contents=["hi"]).to_dict()]

    handler.status = 401
    with pytest.raises(ApplicationError) as excinfo:
        await env.run(
            activities.invoke_model, InvokeModelInput(model="strict", messages=messages)
        )
    assert excinfo.value.type == "AuthenticationError" and excinfo.value.non_retryable
    assert len(handler.requests) == 1

    handler.status = 429
    handler.extra_headers = {"retry-after-ms": "250"}
    with pytest.raises(ApplicationError) as excinfo:
        await env.run(
            activities.invoke_model, InvokeModelInput(model="strict", messages=messages)
        )
    assert excinfo.value.type == "RateLimitError" and not excinfo.value.non_retryable
    assert excinfo.value.next_retry_delay == timedelta(milliseconds=250)
    assert len(handler.requests) == 2

    handler.status = 500
    handler.extra_headers = {}
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ApplicationError) as excinfo:
            await env.run(
                activities.invoke_model,
                InvokeModelInput(model="default", messages=messages),
            )
    assert (
        excinfo.value.type == "InternalServerError" and not excinfo.value.non_retryable
    )
    # The SDK's default client retried twice on its own, and the Activity said so.
    assert len(handler.requests) == 5
    assert any("retries 2 times" in record.getMessage() for record in caplog.records)


class _Address(BaseModel):
    city: str
    zip: str | None = None


class _Person(BaseModel):
    name: str
    age: int
    nickname: str | None = None
    tags: list[str] = Field(default_factory=list)
    address: _Address | None = None
    note: str = Field("", description="free text")


@pytest.mark.parametrize(
    "client_class",
    [OpenAIChatClient, OpenAIChatCompletionClient],
    ids=["responses", "completions"],
)
async def test_response_format_matches_the_native_request(
    local_server: tuple[str, type[_Handler]], client_class: type[Any]
) -> None:
    url, handler = local_server
    handler.status = 400

    def build() -> Any:
        return client_class(
            model="gpt-4o",
            async_client=AsyncOpenAI(api_key="test", base_url=url, max_retries=0),
        )

    messages = [Message(role="user", contents=["hi"])]
    # Natively: the framework's client with the Pydantic class itself.
    with pytest.raises(Exception):
        await build().get_response(messages, options={"response_format": _Person})
    # Through the plugin: the class crosses the Activity boundary as a schema,
    # and the worker's client sends that.
    activities = ChatClientActivities({"model": build})
    with pytest.raises(ApplicationError):
        await ActivityEnvironment().run(
            activities.invoke_model,
            InvokeModelInput(
                model="model",
                messages=[m.to_dict() for m in messages],
                options=dump_options({"response_format": _Person}),
            ),
        )
    native, through_plugin = handler.bodies
    if client_class is OpenAIChatClient:
        sent = native["text"]["format"]
        assert through_plugin["text"] == native["text"]
    else:
        sent = native["response_format"]["json_schema"]
        assert through_plugin["response_format"] == native["response_format"]
    # Both carry the SDK's strict form: strict on, every property required,
    # no additional properties, the None defaults dropped, the nested model
    # rewritten the same way.
    assert sent["strict"] is True
    assert sent["schema"] == to_strict_json_schema(_Person)
    assert sent["schema"]["additionalProperties"] is False
    assert sent["schema"]["required"] == list(_Person.model_fields)
    assert sent["schema"]["$defs"]["_Address"]["required"] == ["city", "zip"]


class _SSEHandler(BaseHTTPRequestHandler):
    """A Responses API endpoint that streams ``deltas`` as server-sent events.

    ``items`` are completed output items streamed before the message, and
    ``annotations`` are added to the message's text.
    """

    deltas: list[str] = []
    items: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).bodies.append(json.loads(raw))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in self._events():
            payload = json.dumps(event)
            self.wfile.write(f"event: {event['type']}\ndata: {payload}\n\n".encode())
        self.wfile.flush()

    def _events(self) -> Iterator[dict[str, Any]]:
        sequence = 0

        def event(data: dict[str, Any]) -> dict[str, Any]:
            nonlocal sequence
            data["sequence_number"] = sequence
            sequence += 1
            return data

        def response(status: str, output: list[Any], usage: Any = None) -> dict:
            return {
                "id": "resp_1",
                "object": "response",
                "created_at": 1700000000,
                "status": status,
                "model": "gpt-4o",
                "output": output,
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "metadata": {},
                "parallel_tool_calls": True,
                "temperature": 1.0,
                "tool_choice": "auto",
                "tools": [],
                "top_p": 1.0,
                "usage": usage,
            }

        full = "".join(type(self).deltas)
        part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        item = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        }
        items = type(self).items
        annotations = type(self).annotations
        index = len(items)
        where = {"item_id": "msg_1", "output_index": index, "content_index": 0}
        yield event(
            {"type": "response.created", "response": response("in_progress", [])}
        )
        yield event(
            {"type": "response.in_progress", "response": response("in_progress", [])}
        )
        for output_index, done in enumerate(items):
            yield event(
                {
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": done,
                }
            )
        yield event(
            {"type": "response.output_item.added", "output_index": index, "item": item}
        )
        yield event({"type": "response.content_part.added", **where, "part": part})
        for delta in type(self).deltas:
            yield event(
                {
                    "type": "response.output_text.delta",
                    **where,
                    "delta": delta,
                    "logprobs": [],
                }
            )
        for annotation_index, annotation in enumerate(annotations):
            yield event(
                {
                    "type": "response.output_text.annotation.added",
                    **where,
                    "annotation_index": annotation_index,
                    "annotation": annotation,
                }
            )
        yield event(
            {"type": "response.output_text.done", **where, "text": full, "logprobs": []}
        )
        done_part = {**part, "text": full, "annotations": annotations}
        yield event({"type": "response.content_part.done", **where, "part": done_part})
        done_item = {**item, "status": "completed", "content": [done_part]}
        yield event(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": done_item,
            }
        )
        usage = {
            "input_tokens": 3,
            "output_tokens": len(type(self).deltas),
            "total_tokens": 3 + len(type(self).deltas),
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        yield event(
            {
                "type": "response.completed",
                "response": response("completed", [*items, done_item], usage),
            }
        )

    def log_message(self, format: str, *args: Any) -> None:
        return


@pytest.fixture
def sse_server() -> Iterator[tuple[str, type[_SSEHandler]]]:
    handler = type(
        "SSEHandler",
        (_SSEHandler,),
        {"deltas": [], "items": [], "annotations": [], "bodies": []},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", handler
    finally:
        server.shutdown()
        server.server_close()


async def test_streamed_record_stays_small_with_the_real_client(
    sse_server: tuple[str, type[_SSEHandler]],
) -> None:
    url, handler = sse_server
    deltas = [f"t{i} " for i in range(200)]
    short_deltas = deltas[:110]
    text = "".join(deltas)
    activities = ChatClientActivities(
        {
            "model": lambda: OpenAIChatClient(
                model="gpt-4o",
                async_client=AsyncOpenAI(api_key="test", base_url=url, max_retries=0),
            )
        }
    )

    async def record_stream(chunks: list[str]) -> list[dict[str, Any]]:
        handler.deltas = chunks
        return await ActivityEnvironment().run(
            activities.invoke_model_streaming,
            InvokeModelStreamingInput(
                model="model",
                messages=[Message(role="user", contents=["hi"]).to_dict()],
                options={"store": False},
            ),
        )

    short_record = await record_stream(short_deltas)
    record = await record_stream(deltas)
    # The merged deltas and the final text each carry one copy of the text.
    # Provider metadata can add a fixed cost, but envelopes must not accumulate
    # as more deltas arrive. Both usage counts are three digits.
    assert len(short_record) == len(record) == 8
    short_size = len(json.dumps(short_record).encode())
    size = len(json.dumps(record).encode())
    added_text = len(text.encode()) - len("".join(short_deltas).encode())
    assert short_size < 8192
    assert size - short_size <= 2 * added_text + 128
    texts = [
        c["text"] for entry in record for c in entry["contents"] if c["type"] == "text"
    ]
    assert texts == [text, text]
    (merged,) = [
        c
        for entry in record
        for c in entry["contents"]
        if c["type"] == "text" and c.get("merge_mode") == "append"
    ]
    assert "logprobs" not in merged["additional_properties"]
    rebuilt = ChatResponse.from_updates([load_update(entry) for entry in record])
    assert rebuilt.text == text.strip()
    assert rebuilt.usage_details is not None
    assert rebuilt.usage_details.get("output_token_count") == 200
    # The option the workflow sends reached the request body.
    assert handler.bodies[0]["store"] is False


@pytest.mark.parametrize("topic", [None, "events"], ids=["no-topic", "with-topic"])
async def test_streamed_record_keeps_the_clients_citation_metadata(
    sse_server: tuple[str, type[_SSEHandler]],
    monkeypatch: pytest.MonkeyPatch,
    topic: str | None,
) -> None:
    url, handler = sse_server
    fake = FakeWorkflowStream()
    install_fake_stream(monkeypatch, fake)
    document = {"id": "doc1", "title": "Refunds", "source": "https://kb.example/r"}
    handler.deltas = ["Refunds take ", "5 days."]
    handler.items = [
        {
            "id": "mcp_1",
            "type": "mcp_call",
            "server_label": "kb",
            "name": "search",
            "arguments": "{}",
            "output": json.dumps(document),
            "error": None,
            "status": "completed",
        }
    ]
    handler.annotations = [
        {
            "type": "url_citation",
            "url": "mcp://searchindex/doc1",
            "title": "doc1",
            "start_index": 0,
            "end_index": 20,
        }
    ]

    def client() -> OpenAIChatClient:
        return OpenAIChatClient(
            model="gpt-4o",
            async_client=AsyncOpenAI(api_key="test", base_url=url, max_retries=0),
        )

    def citations(response: ChatResponse) -> list[Any]:
        return [
            annotation.get("additional_properties")
            for message in response.messages
            for content in message.contents
            if content.type == "text"
            for annotation in content.annotations or []
        ]

    messages = [Message(role="user", contents=["refunds?"])]
    stream = client().get_response(messages, stream=True, options={"store": False})
    native = await stream.get_final_response()
    activities = ChatClientActivities({"model": client})
    record = await ActivityEnvironment().run(
        activities.invoke_model_streaming,
        InvokeModelStreamingInput(
            model="model",
            messages=[message.to_dict() for message in messages],
            options={"store": False},
            streaming_topic=topic,
        ),
    )
    # The client's stream finalizer adds the search document to the citation;
    # the workflow rebuilds the response from the record alone, so the record
    # must carry what the finalizer added.
    rebuilt = ChatResponse.from_updates([load_update(entry) for entry in record])
    assert citations(native) == [
        {
            "annotation_index": 0,
            "mcp_document_id": "doc1",
            "document_title": "Refunds",
            "source": "https://kb.example/r",
        }
    ]
    assert citations(rebuilt) == citations(native)
    if topic is None:
        assert fake.published == []
        return
    # A subscriber got the cited update before the finalizer ran, so it gets
    # the completed update again as a correction.
    corrections = [
        item
        for item in fake.published
        if item["type"] == "chat_response_update_correction"
    ]
    assert corrections, fake.published
    corrected = ChatResponse.from_updates(
        [ChatResponseUpdate.from_dict(item["update"]) for item in corrections]
    )
    assert citations(corrected) == citations(native)
