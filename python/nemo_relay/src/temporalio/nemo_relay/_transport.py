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
_ENDPOINT_BODY: Any = object()
"""Stands for the body the endpoint sent, where a response is handed on as it came. It cannot
be ``None``: that is a result an intercept can return."""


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
        # With the codec a request intercept gets the normalized request and can rewrite it.
        # The endpoint can accept a body that the codec does not read, such as a Responses
        # request with no input. Such a body goes through Relay in its raw form only.
        request_codec: Any | None = codec
        try:
            codec.decode(relay_request)
        except Exception:
            request_codec = None
        # What the endpoint answered: "answered" is its last success, and "failed" is an HTTP
        # error that no success has followed. An execution intercept can call the endpoint more
        # than once.
        upstream: dict[str, httpx2.Response] = {}

        async def send(req: Any) -> Any:
            content = json.dumps(req.content).encode()
            # Relay never sees the credentials, so they come from the caller's request. Every
            # other header is Relay's to edit, and one that an intercept removed stays out.
            headers = {
                k.lower(): v
                for k, v in request.headers.items()
                if k.lower() in _CREDENTIAL_HEADERS
            }
            for k, v in req.headers.items():
                if k.lower() not in _HOP_HEADERS:
                    headers[k.lower()] = str(v)
            headers["content-length"] = str(len(content))
            real = httpx2.Request(
                request.method,
                request.url,
                headers=headers,
                content=content,
                # The client puts its timeouts here, and the inner transport reads them.
                extensions=request.extensions,
            )
            response = await self._inner.handle_async_request(real)
            await response.aread()
            if not response.is_success:
                upstream["failed"] = response
                raise _UpstreamStatus(f"HTTP {response.status_code}")
            upstream.pop("failed", None)
            upstream["answered"] = response
            return json.loads(response.content)

        try:
            result = await llm.execute(
                model,
                relay_request,
                send,
                model_name=model,
                codec=request_codec,
                response_codec=codec,
            )
        except Exception as err:
            failed = upstream.get("failed")
            if failed is not None:
                # Let the OpenAI SDK apply its own status handling (and Temporal its retries).
                # Only an HTTP error is handed on as it came. When the endpoint answered and
                # Relay then failed, for example in an execution intercept, the error is raised
                # instead, so an answer Relay did not finish with never reaches the caller.
                return self._passthrough(failed, request)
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
        answered = upstream.get("answered")
        if answered is None:
            # An execution intercept answered without calling the endpoint.
            return self._json_response(200, {}, result, request)
        return self._passthrough(answered, request, json_body=result)

    @staticmethod
    def _json_response(
        status_code: int, headers: dict[str, str], body: Any, request: httpx2.Request
    ) -> httpx2.Response:
        # Encoded here because httpx2 takes json=None for no body, and null is a result that
        # an intercept can return.
        return httpx2.Response(
            status_code,
            headers={**headers, "content-type": "application/json"},
            content=json.dumps(body).encode(),
            request=request,
        )

    @staticmethod
    def _passthrough(
        response: httpx2.Response,
        request: httpx2.Request,
        *,
        json_body: Any = _ENDPOINT_BODY,
    ) -> httpx2.Response:
        headers = {
            k: v for k, v in response.headers.items() if k.lower() not in _HOP_HEADERS
        }
        if json_body is _ENDPOINT_BODY:
            return httpx2.Response(
                response.status_code,
                headers=headers,
                content=response.content,
                request=request,
            )
        return RelayHttpxTransport._json_response(
            response.status_code, headers, json_body, request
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
