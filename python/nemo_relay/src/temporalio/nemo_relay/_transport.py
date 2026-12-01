"""An httpx2 transport that routes OpenAI-compatible model calls through NeMo Relay.

Works with any OpenAI-compatible endpoint (OpenAI, NVIDIA NIM / build.nvidia.com, a LiteLLM or
Switchyard proxy). Non-streaming ``/chat/completions`` and ``/responses`` requests run through
``nemo_relay.llm.execute`` so Relay conditional guardrails, request intercepts, sanitizers and
exporters apply; everything else passes through untouched.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx2

from temporalio.nemo_relay._errors import RELAY_GUARDRAIL_REJECTED

if TYPE_CHECKING:
    from openai import AsyncOpenAI

_CREDENTIAL_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "anthropic-api-key",
        "x-goog-api-key",
        "cookie",
    }
)
_HOP_HEADERS = frozenset(
    {"content-length", "content-encoding", "transfer-encoding", "connection"}
)
_GUARDRAIL_REJECTED_MARKER = "guardrail rejected"


class _UpstreamStatus(Exception):
    """Raised inside the Relay-managed callable so Relay records an error on the LLM scope."""


class RelayHttpxTransport(httpx2.AsyncBaseTransport):
    """Wrap another transport so managed LLM calls flow through NeMo Relay."""

    def __init__(self, inner: httpx2.AsyncBaseTransport | None = None) -> None:
        """Create the transport around ``inner`` (defaults to ``httpx2.AsyncHTTPTransport``)."""
        self._inner = inner or httpx2.AsyncHTTPTransport()

    async def __aenter__(self) -> RelayHttpxTransport:
        """Enter the wrapped transport."""
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Exit the wrapped transport."""
        await self._inner.__aexit__(*args)

    async def aclose(self) -> None:
        """Close the wrapped transport."""
        await self._inner.aclose()

    @staticmethod
    def _codec_for(path: str) -> Any | None:
        from nemo_relay.codecs import OpenAIChatCodec, OpenAIResponsesCodec

        if path.endswith("/chat/completions"):
            return OpenAIChatCodec()
        if path.endswith("/responses"):
            return OpenAIResponsesCodec()
        return None

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Run a managed LLM call for JSON POSTs to chat/responses endpoints."""
        codec = self._codec_for(request.url.path) if request.method == "POST" else None
        if codec is None:
            return await self._inner.handle_async_request(request)
        try:
            body = json.loads(request.content or b"{}")
        except ValueError:
            return await self._inner.handle_async_request(request)
        if not isinstance(body, dict) or body.get("stream"):
            return await self._inner.handle_async_request(request)

        import nemo_relay
        from nemo_relay import llm

        model = str(body.get("model") or "unknown")
        safe_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _CREDENTIAL_HEADERS and k.lower() not in _HOP_HEADERS
        }
        relay_request = nemo_relay.LLMRequest(safe_headers, body)
        upstream: dict[str, httpx2.Response] = {}

        async def send(req: Any) -> Any:
            content = json.dumps(req.content).encode()
            headers = dict(request.headers)
            for k, v in req.headers.items():
                if k.lower() not in _HOP_HEADERS:
                    headers[k] = str(v)
            headers["content-length"] = str(len(content))
            real = httpx2.Request(
                request.method, request.url, headers=headers, content=content
            )
            response = await self._inner.handle_async_request(real)
            await response.aread()
            upstream["response"] = response
            if response.status_code >= 400:
                raise _UpstreamStatus(f"HTTP {response.status_code}")
            return json.loads(response.content)

        try:
            result = await llm.execute(
                model,
                relay_request,
                send,
                model_name=model,
                codec=None,
                response_codec=codec,
            )
        except Exception as err:
            if "response" in upstream:
                # Let the OpenAI SDK apply its own status handling (and Temporal its retries).
                return self._passthrough(upstream["response"], request)
            message = str(err)
            if isinstance(err, RuntimeError) and _GUARDRAIL_REJECTED_MARKER in message:
                reason = message.split(":", 1)[1].strip() if ":" in message else message
                # A 4xx with x-should-retry=false makes the OpenAI Agents model activity raise a
                # non-retryable ApplicationError instead of a retryable connection error.
                return httpx2.Response(
                    403,
                    headers={
                        "x-should-retry": "false",
                        "x-nemo-relay-guardrail": "rejected",
                    },
                    json={
                        "error": {
                            "message": f"NeMo Relay guardrail rejected LLM call: {reason}",
                            "type": RELAY_GUARDRAIL_REJECTED,
                            "code": "nemo_relay_guardrail_rejected",
                        }
                    },
                    request=request,
                )
            raise
        return self._passthrough(upstream["response"], request, json_body=result)

    @staticmethod
    def _passthrough(
        response: httpx2.Response,
        request: httpx2.Request,
        *,
        json_body: Any | None = None,
    ) -> httpx2.Response:
        headers = {
            k: v for k, v in response.headers.items() if k.lower() not in _HOP_HEADERS
        }
        if json_body is None:
            return httpx2.Response(
                response.status_code,
                headers=headers,
                content=response.content,
                request=request,
            )
        return httpx2.Response(
            response.status_code, headers=headers, json=json_body, request=request
        )


def relay_openai_client(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | httpx2.Timeout | None = 120.0,
    **openai_kwargs: Any,
) -> AsyncOpenAI:
    """Return an ``AsyncOpenAI`` whose calls are NeMo Relay-managed.

    SDK retries are disabled (``max_retries=0``) because the call runs inside a Temporal activity
    whose retry policy owns retries. Point ``base_url`` at NVIDIA NIM
    (``https://integrate.api.nvidia.com/v1``) or any other OpenAI-compatible endpoint.

    Needs the ``openai`` package, which the ``openai-agents`` extra installs.
    """
    from openai import AsyncOpenAI

    http_client = httpx2.AsyncClient(transport=RelayHttpxTransport(), timeout=timeout)
    return AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=0,
        http_client=http_client,
        **openai_kwargs,
    )
