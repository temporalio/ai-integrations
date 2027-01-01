"""Model activity failures carry Temporal's retry decision.

Strands' models raise their own exceptions only for throttling and context window
overflow and re-raise other provider errors unchanged. A request that can never
succeed (400 for an invalid request, 401 or 403 for a bad key or a model without
access, 404 for an unknown model) must fail the model activity as non-retryable,
so the workflow fails instead of re-sending the request under the default
unlimited retry policy. Timeouts, conflicts, rate limits and server errors stay
retryable, as in ``temporalio.google_adk`` and ``temporalio.google_genai``. A
botocore error code that botocore retries, such as ``Throttling``, stays retryable
on a 400, and an ``x-should-retry`` header decides before the status, as in
``temporalio.openai_agents``.

The plugin's default ``BedrockModel`` runs with botocore's ``Stubber``, so the
real Bedrock error handling runs without AWS credentials or network access.
Strands' ``LlamaCppModel`` runs on an httpx ``MockTransport`` for the same reason.
"""

from __future__ import annotations

import sys
import types
from collections.abc import AsyncIterable, Generator
from contextlib import contextmanager
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from strands.types.streaming import StreamEvent

from temporalio import workflow
from temporalio.api.failure.v1 import Failure
from temporalio.client import Client, WorkflowFailureError
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.strands_agents._model_activity import ModelActivity, _InvokeModelInput
from temporalio.strands_agents._plugin import _data_converter
from temporalio.testing import ActivityEnvironment
from temporalio.worker import Worker
from tests.mock_model import MockModel

# The Workflow below is defined in this module, so the sandbox imports it again;
# botocore's Stubber, BedrockModel and httpx are used only outside the Workflow.
with workflow.unsafe.imports_passed_through():
    import httpx
    from botocore.exceptions import ClientError, EventStreamError
    from botocore.stub import Stubber
    from strands.models import BedrockModel, Model
    from strands.models.llamacpp import LlamaCppModel


@pytest.fixture(autouse=True)
def _fake_aws_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    # The Stubber answers before a request is sent; botocore still resolves
    # credentials for the client.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


class _CountingBedrock(BedrockModel):
    """The plugin's default model, answered by botocore's Stubber."""

    def __init__(self, code: str, status: int, message: str) -> None:
        super().__init__(model_id="test-model", region_name="us-east-1")
        self.calls = 0
        self.stubber = Stubber(self.client)
        self.stubber.add_client_error(
            "converse_stream",
            service_error_code=code,
            service_message=message,
            http_status_code=status,
        )

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterable[StreamEvent]:  # type: ignore[override]
        self.calls += 1
        async for event in super().stream(*args, **kwargs):
            yield event


@contextmanager
def _bedrock(
    code: str, status: int, message: str = "refused"
) -> Generator[_CountingBedrock, None, None]:
    model = _CountingBedrock(code, status, message)
    with model.stubber:
        yield model
    model.stubber.assert_no_pending_responses()


class _StatusCodeError(Exception):
    """An error as the OpenAI, Anthropic and other SDKs raise it."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code


class APIStatusError(Exception):
    """An error shaped like ``openai.APIStatusError``, with the httpx response."""

    def __init__(self, status_code: int, headers: dict[str, str]) -> None:
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code
        self.response = httpx.Response(
            status_code,
            headers=headers,
            request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
        )


class _RaisingModel(MockModel):
    def __init__(self, error: Exception) -> None:
        super().__init__([])
        self.error: Exception | None = error

    async def stream(self, *_args: Any, **_kwargs: Any) -> AsyncIterable[StreamEvent]:
        if self.error is not None:
            raise self.error
        yield {"messageStart": {"role": "assistant"}}


async def _run(model: Model, stateful: bool = False) -> BaseException:
    activity = ModelActivity({"m": lambda: model})
    method = activity.invoke_stateful_model if stateful else activity.invoke_model
    with pytest.raises(BaseException) as raised:
        await ActivityEnvironment().run(
            method,
            _InvokeModelInput("m", [{"role": "user", "content": [{"text": "hi"}]}]),
        )
    return raised.value


def _recorded(exc: BaseException) -> Failure:
    """The failure the worker records for an activity that raised ``exc``."""
    failure = Failure()
    converter = _data_converter(None)
    converter.failure_converter.to_failure(exc, converter.payload_converter, failure)
    return failure


@pytest.mark.parametrize("stateful", [False, True], ids=["invoke", "stateful"])
@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("ValidationException", 400),
        ("AccessDeniedException", 403),
        ("ResourceNotFoundException", 404),
    ],
)
async def test_permanent_bedrock_error_is_non_retryable(
    code: str, status: int, stateful: bool
) -> None:
    with _bedrock(code, status) as model:
        exc = await _run(model, stateful)
    assert isinstance(exc, ApplicationError)
    assert exc.non_retryable
    assert exc.type == code
    failure = _recorded(exc)
    assert failure.application_failure_info.type == code, failure
    assert failure.application_failure_info.non_retryable, failure
    assert failure.cause.application_failure_info.type == code, failure


@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("ModelTimeoutException", 408),
        ("ModelNotReadyException", 429),
        ("InternalServerException", 500),
        ("ServiceUnavailableException", 503),
    ],
)
async def test_transient_bedrock_error_stays_retryable(code: str, status: int) -> None:
    with _bedrock(code, status) as model:
        exc = await _run(model)
    assert isinstance(exc, ApplicationError)
    assert not exc.non_retryable
    failure = _recorded(exc)
    assert failure.application_failure_info.type == code, failure
    assert not failure.application_failure_info.non_retryable, failure


async def test_bedrock_throttling_stays_retryable() -> None:
    """Strands raises its own ModelThrottledException, which is left as it is."""
    with _bedrock("ThrottlingException", 429, "Too many requests") as model:
        exc = await _run(model)
    failure = _recorded(exc)
    assert failure.application_failure_info.type == "ModelThrottledException", failure
    assert not failure.application_failure_info.non_retryable, failure


@pytest.mark.parametrize(
    "code",
    [
        "Throttling",
        "ThrottledException",
        "RequestThrottledException",
        "TooManyRequestsException",
        "RequestTimeout",
    ],
)
async def test_retryable_bedrock_code_on_400_stays_retryable(code: str) -> None:
    """Botocore retries these codes whatever the status, and Strands re-raises them."""
    with _bedrock(code, 400, "Rate exceeded") as model:
        exc = await _run(model)
    assert isinstance(exc, ApplicationError)
    assert isinstance(exc.__cause__, ClientError)
    assert exc.__cause__.response.get("Error", {}).get("Code") == code
    assert not exc.non_retryable
    assert not _recorded(exc).application_failure_info.non_retryable


async def test_bedrock_context_overflow_keeps_its_type() -> None:
    """A 400 that Strands reads as a context overflow still reaches TemporalModel as one."""
    with _bedrock(
        "ValidationException", 400, "Input is too long for requested model"
    ) as model:
        exc = await _run(model)
    failure = _recorded(exc)
    assert failure.application_failure_info.type == "ContextWindowOverflowException", (
        failure
    )
    assert failure.application_failure_info.non_retryable, failure


@pytest.mark.parametrize(("status", "non_retryable"), [(401, True), (429, False)])
async def test_status_code_attribute_is_classified(
    status: int, non_retryable: bool
) -> None:
    error = _StatusCodeError(status)
    exc = await _run(_RaisingModel(error))
    assert exc.__cause__ is error
    failure = _recorded(exc)
    assert failure.application_failure_info.type == "_StatusCodeError", failure
    assert failure.application_failure_info.non_retryable == non_retryable, failure


@pytest.mark.parametrize(
    ("status", "headers", "non_retryable"),
    [
        (400, {"x-should-retry": "true"}, False),
        (401, {"X-Should-Retry": "true"}, False),
        (503, {"x-should-retry": "false"}, True),
        (429, {"x-should-retry": "false"}, True),
        (400, {}, True),
        (503, {}, False),
        (400, {"x-should-retry": "yes"}, True),
    ],
    ids=[
        "true_on_400",
        "true_on_401",
        "false_on_503",
        "false_on_429",
        "none_on_400",
        "none_on_503",
        "other_value_on_400",
    ],
)
async def test_should_retry_header_overrides_status(
    status: int, headers: dict[str, str], non_retryable: bool
) -> None:
    """The OpenAI and Anthropic clients follow ``x-should-retry`` before the status."""
    error = APIStatusError(status, headers)
    exc = await _run(_RaisingModel(error))
    assert exc.__cause__ is error
    failure = _recorded(exc)
    assert failure.application_failure_info.type == "APIStatusError", failure
    assert failure.application_failure_info.non_retryable == non_retryable, failure


@pytest.mark.parametrize(
    ("status", "headers", "non_retryable"),
    [
        (401, {}, True),
        (404, {}, True),
        (429, {}, False),
        (500, {}, False),
        (401, {"x-should-retry": "true"}, False),
        (429, {"x-should-retry": "false"}, True),
    ],
    ids=["401", "404", "429", "500", "true_on_401", "false_on_429"],
)
async def test_llamacpp_response_status_is_classified(
    status: int, headers: dict[str, str], non_retryable: bool
) -> None:
    """LlamaCppModel re-raises httpx's error, whose status is only on its response."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, headers=headers, json={"error": {}})

    model = LlamaCppModel()
    model.client = httpx.AsyncClient(
        base_url=model.base_url, transport=httpx.MockTransport(respond)
    )
    async with model.client:
        exc = await _run(model)
    assert len(requests) == 1
    failure = _recorded(exc)
    assert failure.application_failure_info.type == "HTTPStatusError", failure
    assert failure.application_failure_info.non_retryable == non_retryable, failure
    assert isinstance(exc, ApplicationError)
    assert isinstance(exc.__cause__, httpx.HTTPStatusError)


async def test_genai_code_is_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    """google-genai's APIError, which Strands' GeminiModel re-raises, has ``code``."""

    class APIError(Exception):
        def __init__(self, code: int) -> None:
            super().__init__(f"{code} NOT_FOUND")
            self.code = code

    errors = types.ModuleType("google.genai.errors")
    errors.APIError = APIError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.genai.errors", errors)
    failure = _recorded(await _run(_RaisingModel(APIError(404))))
    assert failure.application_failure_info.type == "APIError", failure
    assert failure.application_failure_info.non_retryable, failure


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("connection reset"),
        _StatusCodeError(200),
        # An error event in a Bedrock response stream, as botocore parses it.
        EventStreamError(
            {"Error": {"Code": "internalServerException", "Message": "boom"}},
            "ConverseStream",
        ),
    ],
    ids=["no_status", "not_an_error_status", "bedrock_stream_error_event"],
)
async def test_error_without_error_status_is_unchanged(error: Exception) -> None:
    exc = await _run(_RaisingModel(error))
    assert exc is error
    assert not _recorded(exc).application_failure_info.non_retryable


@workflow.defn
class DefaultRetryPolicyWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = TemporalAgent(
            model="bedrock", start_to_close_timeout=timedelta(seconds=10)
        )
        return str(await agent.invoke_async("hi"))


async def test_permanent_bedrock_error_fails_workflow(client: Client) -> None:
    """With the default unlimited retry policy, a 403 fails the Workflow at once."""
    model = _CountingBedrock(
        "AccessDeniedException",
        403,
        "You don't have access to the model with the specified model ID.",
    )
    model.stubber.activate()

    task_queue = f"test_permanent_bedrock_error-{uuid4()}"
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[DefaultRetryPolicyWorkflow],
        plugins=[StrandsPlugin(models={"bedrock": lambda: model})],
    ):
        with pytest.raises(WorkflowFailureError) as err:
            await client.execute_workflow(
                DefaultRetryPolicyWorkflow.run,
                id=f"test_permanent_bedrock_error_{uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(seconds=20),
            )
    cause = err.value.cause
    assert isinstance(cause, ActivityError)
    assert isinstance(cause.cause, ApplicationError)
    assert cause.cause.type == "AccessDeniedException"
    assert cause.cause.non_retryable
    assert model.calls == 1
