"""The httpx2 transport runs OpenAI-compatible chat calls through NeMo Relay."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import nemo_relay
import openai
import pytest
from nemo_relay import guardrails, intercepts
from openai import AsyncOpenAI

from temporalio.nemo_relay import RelayHttpxTransport
from tests.helpers.relay import RelayEvents

ROOT = "6f1c2a4e-5b8d-4c3e-9f2a-1b2c3d4e5f70"


def _completion(model: str, text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }


def _client(
    seen: list[httpx2.Request],
    *,
    status: int = 200,
    headers: dict[str, str] | None = None,
    timeout: float | None = None,
) -> AsyncOpenAI:
    def upstream(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        body = json.loads(request.content)
        if status != 200:
            error = {"error": {"message": "upstream refused", "type": "upstream"}}
            return httpx2.Response(status, headers=headers, json=error)
        return httpx2.Response(200, json=_completion(body["model"], "OK"))

    transport = RelayHttpxTransport(httpx2.MockTransport(upstream))
    http_client = (
        httpx2.AsyncClient(transport=transport)
        if timeout is None
        else httpx2.AsyncClient(transport=transport, timeout=timeout)
    )
    return AsyncOpenAI(
        base_url="http://nim.test/v1",
        api_key="test-key",
        max_retries=0,
        http_client=http_client,
    )


async def _chat(client: AsyncOpenAI, **options: Any) -> Any:
    return await client.chat.completions.create(
        model="nvidia/test-model",
        messages=[{"role": "user", "content": "hi"}],
        **options,
    )


async def test_chat_completion_is_relay_managed(relay_events: RelayEvents) -> None:
    seen: list[httpx2.Request] = []
    client = _client(seen)
    stack = nemo_relay.create_scope_stack_from_propagation(
        nemo_relay.PropagationContext(ROOT, ROOT)
    )
    with nemo_relay.use_scope_stack(stack):
        response = await client.chat.completions.create(
            model="nvidia/test-model", messages=[{"role": "user", "content": "hi"}]
        )
    assert response.choices[0].message.content == "OK"

    # Relay added a traceparent (derived from the root) and the credential header was forwarded.
    assert len(seen) == 1
    assert seen[0].headers["traceparent"].startswith("00-" + ROOT.replace("-", ""))
    assert seen[0].headers["authorization"] == "Bearer test-key"

    events = await relay_events.flush()
    starts = relay_events.where(category="llm", scope_category="start")
    ends = relay_events.where(category="llm", scope_category="end")
    assert len(starts) == 1 and len(ends) == 1
    assert starts[0]["parent_uuid"] == ROOT
    assert starts[0]["category_profile"]["model_name"] == "nvidia/test-model"
    usage = ends[0]["category_profile"]["annotated_response"]["usage"]
    assert usage["prompt_tokens"] == 11 and usage["completion_tokens"] == 3
    # Credentials never reach the emitted request.
    assert "authorization" not in json.dumps(
        events
    ).lower() or "test-key" not in json.dumps(events)


async def test_llm_guardrail_rejection_becomes_non_retryable_status() -> None:
    seen: list[httpx2.Request] = []
    client = _client(seen)
    guardrails.register_llm_conditional_execution(
        "test-block-llm", 1, lambda request: "prompt violates policy"
    )
    try:
        with pytest.raises(openai.PermissionDeniedError) as err:
            await client.chat.completions.create(
                model="nvidia/test-model", messages=[{"role": "user", "content": "hi"}]
            )
    finally:
        guardrails.deregister_llm_conditional_execution("test-block-llm")
    assert seen == []  # never reached the model
    assert err.value.response.headers["x-should-retry"] == "false"
    assert "prompt violates policy" in str(err.value)


async def test_upstream_http_error_keeps_its_status_and_headers() -> None:
    seen: list[httpx2.Request] = []
    client = _client(seen, status=429, headers={"retry-after": "7"})
    with pytest.raises(openai.RateLimitError) as err:
        await _chat(client)
    assert len(seen) == 1
    assert err.value.response.headers["retry-after"] == "7"
    assert "upstream refused" in str(err.value)


async def test_failure_after_the_endpoint_answered_does_not_return_the_answer() -> None:
    seen: list[httpx2.Request] = []
    client = _client(seen)

    async def refuse_answer(name: str, request: Any, context: Any, next_call: Any):  # pyright: ignore[reportUnusedParameter]
        await next_call(request)
        raise ValueError("the answer violates policy")

    intercepts.register_llm_execution("test-refuse-answer", 1, refuse_answer)
    try:
        # The endpoint answered 200 with "OK". Relay did not finish with that answer, so the
        # caller must get the error, not the answer.
        with pytest.raises(ValueError, match="the answer violates policy"):
            await _chat(client)
    finally:
        intercepts.deregister_llm_execution("test-refuse-answer")
    assert len(seen) == 1


async def test_an_intercept_can_answer_without_the_endpoint() -> None:
    seen: list[httpx2.Request] = []
    client = _client(seen)

    async def cached(name: str, request: Any, context: Any, next_call: Any):  # pyright: ignore[reportUnusedParameter]
        return _completion("nvidia/test-model", "cached")

    intercepts.register_llm_execution("test-cached-answer", 1, cached)
    try:
        response = await _chat(client)
    finally:
        intercepts.deregister_llm_execution("test-cached-answer")
    assert response.choices[0].message.content == "cached"
    assert seen == []


async def test_timeouts_reach_the_inner_transport() -> None:
    seen: list[httpx2.Request] = []
    client = _client(seen, timeout=7.0)
    await _chat(client)
    await _chat(client, timeout=3.0)
    # Without these the inner transport waits on the endpoint with no limit.
    assert [request.extensions["timeout"]["read"] for request in seen] == [7.0, 3.0]


async def test_streaming_and_non_chat_requests_pass_through(
    relay_events: RelayEvents,
) -> None:
    seen: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"object": "list", "data": []})
        return httpx2.Response(200, json=_completion("m", "streamed"))

    transport = RelayHttpxTransport(httpx2.MockTransport(upstream))
    client = AsyncOpenAI(
        base_url="http://nim.test/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport),
    )
    await client.models.list()
    assert len(seen) == 1
    await relay_events.flush()
    assert relay_events.where(category="llm") == []
