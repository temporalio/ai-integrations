"""Model calls in OpenAI's background mode, which a submit and a retrieve activity run."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import sys
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from agents import (
    Agent,
    ItemHelpers,
    ModelSettings,
    Runner,
    set_default_openai_client,
)
from agents.exceptions import ModelBehaviorError
from agents.models import _openai_shared
from openai import AsyncOpenAI

from temporalio import workflow
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.common import RetryPolicy
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    ApplicationErrorCategory,
    CancelledError,
    RetryState,
)
from temporalio.openai_agents import ModelActivityParameters, OpenAIAgentsPlugin
from temporalio.openai_agents._background_responses import (
    BACKGROUND_RESPONSES_PATCH,
    CANCELLED_ERROR_TYPE,
    RUNNING_ERROR_TYPE,
    requests_background,
    retrieval_retry_policy,
    retry_delay,
)
from temporalio.openai_agents._invoke_model_activity import (
    ActivityModelInput,
    BackgroundResponseInput,
    CancelBackgroundResponseInput,
    ModelActivity,
    ModelTracingInput,
)
from temporalio.openai_agents.testing import (
    AgentEnvironment,
    ResponseBuilders,
    TestModel,
    TestModelProvider,
)
from temporalio.testing import ActivityEnvironment
from temporalio.workflow import ActivityCancellationType
from tests.helpers import assert_eventually, new_worker

if TYPE_CHECKING:
    # Imported where used: the workflow sandbox re-imports this module.
    import httpx2

BACKGROUND = ModelSettings(extra_args={"background": True})


@dataclass
class Job:
    """A response that the fake Responses API runs."""

    id: str
    status: str = "queued"
    # A held response stays in_progress. Otherwise the next read finds it ended.
    held: bool = False
    final: str = "completed"
    error_code: str = "server_error"

    def advance(self) -> None:
        if self.status == "queued":
            self.status = "in_progress"
        elif self.status == "in_progress" and not self.held:
            self.status = self.final

    def body(self) -> dict[str, Any]:
        completed = self.status == "completed"
        return {
            "id": self.id,
            "object": "response",
            "created_at": 0,
            "model": "gpt-4o",
            "status": self.status,
            "background": True,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": (
                [
                    ResponseBuilders.response_output_message("Done.").model_dump(
                        mode="json"
                    )
                ]
                if completed
                else []
            ),
            "error": (
                {"code": self.error_code, "message": "The response failed."}
                if self.status == "failed"
                else None
            ),
            "incomplete_details": (
                {"reason": "max_output_tokens"} if self.status == "incomplete" else None
            ),
            "usage": (
                {
                    "input_tokens": 3,
                    "output_tokens": 5,
                    "total_tokens": 8,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                }
                if completed
                else None
            ),
        }


class FakeResponsesAPI:
    """An in-memory OpenAI Responses API that runs background responses as jobs."""

    def __init__(self) -> None:
        import httpx2

        self.jobs: dict[str, Job] = {}
        self.creates: list[dict[str, Any]] = []
        self.reads: list[httpx2.Request] = []
        self.cancels: list[httpx2.Request] = []
        # For the responses that creates start, in order; the last one repeats.
        self.finals = ["completed"]
        self.hold = False
        self.error_code = "server_error"
        # Status codes to answer the next reads and cancels with.
        self.read_errors: list[int] = []
        self.cancel_errors: list[int] = []
        self._ids = itertools.count(1)
        self.http_client = httpx2.AsyncClient(
            transport=httpx2.MockTransport(self.handle)
        )
        self.client = AsyncOpenAI(
            api_key="not-a-real-key",
            base_url="https://openai.invalid/v1",
            http_client=self.http_client,
            max_retries=0,
        )

    def add(self, response_id: str, status: str) -> None:
        """A response that an earlier submission started."""
        self.jobs[response_id] = Job(response_id, status, error_code=self.error_code)

    def release(self) -> None:
        """Let every response end, including any that creates start later."""
        self.hold = False
        for job in self.jobs.values():
            job.held = False

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        import httpx2

        if request.method == "POST" and request.url.path == "/v1/responses":
            body = json.loads(request.content)
            self.creates.append(body)
            created = Job(
                f"resp_{next(self._ids)}",
                held=self.hold,
                final=self.finals[min(len(self.creates), len(self.finals)) - 1],
                error_code=self.error_code,
            )
            if not body.get("background"):
                created.status = "completed"
            self.jobs[created.id] = created
            return httpx2.Response(200, json=created.body())
        match = re.fullmatch(r"/v1/responses/([^/]+)(/cancel)?", request.url.path)
        assert match, f"unexpected request {request.method} {request.url.path}"
        job = self.jobs.get(match[1])
        errors = self.read_errors
        if match[2]:
            self.cancels.append(request)
            errors = self.cancel_errors
        else:
            self.reads.append(request)
        if errors:
            return httpx2.Response(
                errors.pop(0),
                json={"error": {"message": "error", "type": "error", "code": None}},
            )
        if match[2] and job and job.status in ("queued", "in_progress"):
            job.status = "cancelled"
        if job is None:
            return httpx2.Response(
                404, json={"error": {"message": "not found", "type": "error"}}
            )
        response = httpx2.Response(200, json=job.body())
        # After the answer, so that a read can find a response queued.
        job.advance()
        return response


@pytest_asyncio.fixture
async def api(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[FakeResponsesAPI]:
    """A fake Responses API behind the default provider's client."""
    fake = FakeResponsesAPI()
    monkeypatch.setattr(_openai_shared, "_default_openai_client", fake.client)
    yield fake
    await fake.http_client.aclose()


def response_ids(requests: list[httpx2.Request]) -> list[str]:
    return [request.url.path.split("/")[3] for request in requests]


def model_input(settings: ModelSettings = BACKGROUND) -> ActivityModelInput:
    return ActivityModelInput(
        model_name="gpt-4o",
        input="Review the findings.",
        model_settings=settings,
        tracing=ModelTracingInput.DISABLED,
    )


def background_input(
    response_id: str, settings: ModelSettings = BACKGROUND
) -> BackgroundResponseInput:
    return BackgroundResponseInput(**model_input(settings), response_id=response_id)


async def retrieve(response_id: str, settings: ModelSettings = BACKGROUND) -> Any:
    return await ActivityEnvironment().run(
        ModelActivity().retrieve_background_response,
        background_input(response_id, settings),
    )


def test_background_is_requested_in_extra_args_or_extra_body():
    assert requests_background(ModelSettings(extra_args={"background": True}))
    assert requests_background(ModelSettings(extra_body={"background": True}))
    assert not requests_background(ModelSettings(extra_args={"background": False}))
    assert not requests_background(ModelSettings(extra_body={"stream": True}))
    assert not requests_background(ModelSettings())


def test_retry_delay_follows_the_server_rules():
    retryable = ApplicationError("failed", type=ModelBehaviorError.__name__)
    # Temporal's defaults: 1 s, doubling, up to 100 times the first wait, no limit.
    assert [retry_delay(None, n, retryable) for n in (1, 2, 3)] == [
        timedelta(seconds=1),
        timedelta(seconds=2),
        timedelta(seconds=4),
    ]
    assert retry_delay(None, 50, retryable) == timedelta(seconds=100)
    assert retry_delay(None, 5000, retryable) == timedelta(seconds=100)
    policy = RetryPolicy(
        initial_interval=timedelta(seconds=3),
        backoff_coefficient=1.5,
        maximum_interval=timedelta(seconds=5),
        maximum_attempts=3,
    )
    assert retry_delay(policy, 2, retryable) == timedelta(seconds=4.5)
    assert retry_delay(policy, 3, retryable) is None
    final = ApplicationError("refused", type="ModelBehaviorError", non_retryable=True)
    assert retry_delay(None, 1, final) is None
    listed = RetryPolicy(non_retryable_error_types=[ModelBehaviorError.__name__])
    assert retry_delay(listed, 1, retryable) is None
    # No retry starts after the schedule_to_close_timeout.
    assert retry_delay(None, 1, retryable, timedelta(seconds=2)) == timedelta(seconds=1)
    assert retry_delay(None, 1, retryable, timedelta(seconds=0.5)) is None


def test_retrieval_never_retries_a_response_that_ended():
    policy = retrieval_retry_policy(RetryPolicy(non_retryable_error_types=["Mine"]))
    assert policy.non_retryable_error_types == [
        "Mine",
        ModelBehaviorError.__name__,
        CANCELLED_ERROR_TYPE,
    ]
    assert retrieval_retry_policy(None).maximum_attempts == 0


async def test_submit_starts_the_response_and_returns_its_id(api: FakeResponsesAPI):
    """With ``background`` in ``extra_body``: the workflow tests set it in ``extra_args``."""
    response_id = await ActivityEnvironment().run(
        ModelActivity().submit_background_response,
        model_input(ModelSettings(extra_body={"background": True})),
    )

    assert response_id == "resp_1"
    assert [body["background"] for body in api.creates] == [True]
    assert api.reads == [] and api.cancels == []


async def test_submit_goes_over_http_when_the_websocket_is_set(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(_openai_shared, "_use_responses_websocket_by_default", True)

    response_id = await ActivityEnvironment().run(
        ModelActivity().submit_background_response, model_input()
    )

    assert response_id == "resp_1"
    assert len(api.creates) == 1


async def test_submit_sends_nothing_when_the_response_couldnt_be_read(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """With a custom provider the plugin can't reach the client, and Chat Completions has
    no background mode. The workflow then runs the call as before."""
    custom = ModelActivity(
        model_provider=TestModelProvider(
            TestModel.returning_responses([ResponseBuilders.output_message("Hi")])
        )
    )
    assert (
        await ActivityEnvironment().run(
            custom.submit_background_response, model_input()
        )
        is None
    )
    monkeypatch.setattr(_openai_shared, "_use_responses_by_default", False)
    chat = ModelActivity()
    assert (
        await ActivityEnvironment().run(chat.submit_background_response, model_input())
        is None
    )
    assert api.creates == []


async def test_a_response_without_an_id_fails_the_submission(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """A gateway can answer with a null ID: the client doesn't validate."""
    body = Job.body
    monkeypatch.setattr(Job, "body", lambda job: {**body(job), "id": None})

    with pytest.raises(ApplicationError) as raised:
        await ActivityEnvironment().run(
            ModelActivity().submit_background_response, model_input()
        )

    assert raised.value.non_retryable
    assert "without a response ID" in str(raised.value)
    assert len(api.creates) == 1


async def test_a_worker_with_a_custom_provider_cant_check_a_response():
    custom = ModelActivity(
        model_provider=TestModelProvider(
            TestModel.returning_responses([ResponseBuilders.output_message("Hi")])
        )
    )

    with pytest.raises(ApplicationError) as raised:
        await ActivityEnvironment().run(
            custom.retrieve_background_response, background_input("resp_7")
        )

    assert raised.value.non_retryable
    assert "custom model_provider" in str(raised.value)


@pytest.mark.parametrize("status", ["queued", "in_progress"])
async def test_a_running_response_fails_the_check_retryably(
    api: FakeResponsesAPI, status: str
):
    api.add("resp_7", status)

    with pytest.raises(ApplicationError) as raised:
        await retrieve("resp_7")

    assert raised.value.type == RUNNING_ERROR_TYPE
    assert not raised.value.non_retryable
    # Logged at debug level, and kept out of the failure metrics.
    assert raised.value.category == ApplicationErrorCategory.BENIGN
    assert response_ids(api.reads) == ["resp_7"]


async def test_an_ended_response_becomes_the_sdks_reply(api: FakeResponsesAPI):
    """The SDK builds the reply from the response, read again with the request's options."""
    api.add("resp_7", "completed")
    settings = ModelSettings(
        extra_args={"background": True},
        extra_headers={"x-gateway": "yes"},
        extra_query={"tenant": "t1"},
        response_include=["reasoning.encrypted_content"],
    )

    response = await retrieve("resp_7", settings)

    assert ItemHelpers.extract_text(response.output[0]) == "Done."
    assert response.response_id == "resp_7"
    assert response.usage.total_tokens == 8
    assert response_ids(api.reads) == ["resp_7", "resp_7"]
    for read in api.reads:
        assert read.headers["x-gateway"] == "yes"
        assert read.url.params["tenant"] == "t1"
    # The check reads only the status. The read for the reply asks for what the
    # request asked for.
    assert "include[]" not in api.reads[0].url.params
    assert api.reads[1].url.params["include[]"] == "reasoning.encrypted_content"
    assert api.creates == []


@pytest.mark.parametrize("status", ["failed", "incomplete"])
async def test_a_response_that_failed_raises_as_without_background_mode(
    api: FakeResponsesAPI, status: str
):
    api.add("resp_7", status)

    with pytest.raises(ModelBehaviorError):
        await retrieve("resp_7")


@pytest.mark.parametrize("code", ["context_length_exceeded", "invalid_prompt"])
async def test_an_input_that_openai_refuses_is_final(api: FakeResponsesAPI, code: str):
    api.error_code = code
    api.add("resp_7", "failed")

    with pytest.raises(ApplicationError) as raised:
        await retrieve("resp_7")

    assert raised.value.non_retryable
    assert raised.value.type == ModelBehaviorError.__name__
    assert str(raised.value) == (
        f"ModelBehaviorError: Non retryable OpenAI error code: {code}"
    )
    assert isinstance(raised.value.__cause__, ModelBehaviorError)


async def test_a_response_cancelled_elsewhere_fails_the_check(api: FakeResponsesAPI):
    api.add("resp_7", "cancelled")

    with pytest.raises(ApplicationError) as raised:
        await retrieve("resp_7")

    assert raised.value.type == CANCELLED_ERROR_TYPE
    assert not raised.value.non_retryable


@pytest.mark.parametrize(("status", "retryable"), [(404, False), (500, True)])
async def test_a_failed_check_is_classified_like_any_model_call(
    api: FakeResponsesAPI, status: int, retryable: bool
):
    api.add("resp_7", "in_progress")
    api.read_errors = [status]

    with pytest.raises(ApplicationError) as raised:
        await retrieve("resp_7")

    assert raised.value.non_retryable is not retryable


async def test_cancel_repeats_the_request_options(api: FakeResponsesAPI):
    api.add("resp_7", "in_progress")
    settings = ModelSettings(
        extra_args={"background": True},
        extra_headers={"x-gateway": "yes"},
        extra_query={"tenant": "t1"},
    )

    await ActivityEnvironment().run(
        ModelActivity().cancel_background_response,
        CancelBackgroundResponseInput(response_id="resp_7", model_settings=settings),
    )

    assert response_ids(api.cancels) == ["resp_7"]
    assert api.cancels[0].headers["x-gateway"] == "yes"
    assert api.cancels[0].url.params["tenant"] == "t1"
    assert api.jobs["resp_7"].status == "cancelled"


async def _review(settings: ModelSettings) -> str:
    agent = Agent[None](
        name="Reviewer",
        instructions="Review the findings.",
        model="gpt-4o",
        model_settings=settings,
    )
    result = await Runner.run(agent, "Review the findings.")
    return result.final_output


@workflow.defn
class BackgroundAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        return await _review(BACKGROUND)


@workflow.defn
class ForegroundAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        return await _review(ModelSettings())


# One check a second, the shortest wait the dev server's retry timers keep.
QUICK = ModelActivityParameters(
    start_to_close_timeout=timedelta(seconds=10),
    background_retrieval_retry_policy=RetryPolicy(backoff_coefficient=1.0),
)


async def activity_types(handle: WorkflowHandle[Any, Any]) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name
        async for event in handle.fetch_history_events()
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
    ]


async def patched(handle: WorkflowHandle[Any, Any]) -> bool:
    """Whether the run recorded the background patch's marker."""
    markers = [
        str(event.marker_recorded_event_attributes)
        async for event in handle.fetch_history_events()
        if event.event_type == EventType.EVENT_TYPE_MARKER_RECORDED
    ]
    return any(BACKGROUND_RESPONSES_PATCH in marker for marker in markers)


async def result(handle: WorkflowHandle[Any, str]) -> str:
    """The workflow's result, within a minute, so that a broken version fails rather
    than waits forever."""
    return await asyncio.wait_for(handle.result(), timeout=60)


async def until(
    condition: Callable[[], object], timeout: timedelta = timedelta(seconds=20)
) -> None:
    async def check() -> None:
        assert condition()

    await assert_eventually(check, timeout=timeout, interval=timedelta(milliseconds=20))


@asynccontextmanager
async def started(
    client: Client,
    workflow_class: type,
    params: ModelActivityParameters = QUICK,
    model: TestModel | None = None,
) -> AsyncGenerator[WorkflowHandle[Any, str]]:
    """Start ``workflow_class`` on a Worker with the plugin, and yield its handle."""
    async with AgentEnvironment(model_params=params, model=model) as env:
        client = env.applied_on_client(client)
        async with new_worker(client, workflow_class) as worker:
            yield await client.start_workflow(
                workflow_class.run,  # type: ignore[attr-defined]
                id=f"openai-background-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )


async def test_a_background_call_returns_the_finished_response(
    client: Client, api: FakeResponsesAPI
):
    async with started(client, BackgroundAgentWorkflow) as handle:
        assert await result(handle) == "Done."

        assert await activity_types(handle) == [
            "submit_background_response",
            "retrieve_background_response",
        ]
        assert await patched(handle)
    assert len(api.creates) == 1
    # queued, in_progress, then completed and the read for the reply.
    assert response_ids(api.reads) == ["resp_1"] * 4
    assert api.cancels == []


async def test_a_call_without_background_runs_as_before(
    client: Client, api: FakeResponsesAPI
):
    async with started(client, ForegroundAgentWorkflow) as handle:
        assert await result(handle) == "Done."

        assert await activity_types(handle) == ["invoke_model_activity"]
        assert not await patched(handle)
    assert [body.get("background") for body in api.creates] == [None]


async def test_a_custom_provider_runs_the_call_as_before(client: Client):
    """As in the Agents SDK alone, its model gets ``background`` as a setting."""
    model = TestModel.returning_responses([ResponseBuilders.output_message("Hi")])
    async with started(client, BackgroundAgentWorkflow, model=model) as handle:
        assert await result(handle) == "Hi"
        assert await activity_types(handle) == [
            "submit_background_response",
            "invoke_model_activity",
        ]


@pytest.mark.parametrize(
    ("cancellation_type", "local", "cancels"),
    [
        (ActivityCancellationType.TRY_CANCEL, False, ["resp_1"]),
        (ActivityCancellationType.WAIT_CANCELLATION_COMPLETED, False, ["resp_1"]),
        (ActivityCancellationType.ABANDON, False, []),
        (ActivityCancellationType.TRY_CANCEL, True, ["resp_1"]),
    ],
    ids=["try-cancel", "wait-cancellation-completed", "abandon", "local-try-cancel"],
)
async def test_cancelling_the_workflow_cancels_the_response(
    client: Client,
    api: FakeResponsesAPI,
    cancellation_type: ActivityCancellationType,
    local: bool,
    cancels: list[str],
):
    """The cancel lands while the check waits for its next attempt. ``ABANDON`` sends no
    cancel, so the response runs to the end."""
    api.hold = True
    params = replace(
        QUICK,
        cancellation_type=cancellation_type,
        use_local_activity=local,
        background_retrieval_retry_policy=RetryPolicy(
            initial_interval=timedelta(seconds=30)
        ),
    )
    async with started(client, BackgroundAgentWorkflow, params) as handle:
        await until(lambda: api.reads)
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as raised:
            await result(handle)
        assert isinstance(raised.value.cause, CancelledError)

    assert response_ids(api.cancels) == cancels


@pytest.mark.parametrize(
    ("cancellation_type", "cancel_error"),
    [
        (ActivityCancellationType.TRY_CANCEL, None),
        (ActivityCancellationType.TRY_CANCEL, 404),
        (ActivityCancellationType.ABANDON, None),
    ],
    ids=["cancel-succeeds", "cancel-fails", "abandon"],
)
async def test_the_retrieval_deadline_cancels_the_response(
    client: Client,
    api: FakeResponsesAPI,
    cancellation_type: ActivityCancellationType,
    cancel_error: int | None,
):
    """A cancel that fails is logged, and the call fails with retrieval's error.
    ``ABANDON`` skips the cancel only when the workflow cancels the call."""
    api.hold = True
    api.cancel_errors = [cancel_error] if cancel_error else []
    params = replace(
        QUICK,
        cancellation_type=cancellation_type,
        background_retrieval_timeout=timedelta(seconds=3),
    )
    async with started(client, BackgroundAgentWorkflow, params) as handle:
        with pytest.raises(WorkflowFailureError) as raised:
            await result(handle)

    error = raised.value.cause
    assert isinstance(error, ActivityError)
    # The cause is the last check's failure, or a timeout when the deadline passes
    # while the next check waits.
    assert error.retry_state == RetryState.TIMEOUT
    assert response_ids(api.cancels) == ["resp_1"]


@pytest.mark.parametrize(
    ("final", "local"),
    [
        ("failed", False),
        ("incomplete", False),
        ("cancelled", False),
        ("failed", True),
    ],
    ids=["failed", "incomplete", "cancelled", "local-failed"],
)
async def test_a_response_that_ends_without_an_answer_is_submitted_again(
    client: Client, api: FakeResponsesAPI, final: str, local: bool
):
    api.finals = [final, "completed"]
    params = replace(QUICK, use_local_activity=local)
    async with started(client, BackgroundAgentWorkflow, params) as handle:
        assert await result(handle) == "Done."

    assert len(api.creates) == 2
    assert api.cancels == []


@pytest.mark.parametrize(
    ("error_code", "overrides", "creates"),
    [
        ("server_error", {"retry_policy": RetryPolicy(maximum_attempts=2)}, 2),
        ("context_length_exceeded", {}, 1),
        (
            "server_error",
            # Each response fails after about 2 s. The second starts at about 10 s, and
            # a third would start at about 20 s, after the deadline.
            {
                "retry_policy": RetryPolicy(
                    initial_interval=timedelta(seconds=8), backoff_coefficient=1.0
                ),
                "schedule_to_close_timeout": timedelta(seconds=15),
            },
            2,
        ),
    ],
    ids=["attempts-used-up", "refused", "deadline"],
)
async def test_the_retry_policy_ends_a_call_whose_responses_fail(
    client: Client,
    api: FakeResponsesAPI,
    error_code: str,
    overrides: dict[str, Any],
    creates: int,
):
    api.finals = ["failed"]
    api.error_code = error_code
    params = replace(QUICK, **overrides)
    async with started(client, BackgroundAgentWorkflow, params) as handle:
        with pytest.raises(WorkflowFailureError) as raised:
            await result(handle)

    error = raised.value.cause
    assert isinstance(error, ActivityError)
    assert isinstance(error.cause, ApplicationError)
    assert error.cause.type == ModelBehaviorError.__name__
    assert len(api.creates) == creates
    assert api.cancels == []


@pytest.mark.parametrize(
    ("local", "cancel_error"),
    [(False, None), (True, None), (True, 404)],
    ids=["regular", "local", "local-cancel-fails"],
)
async def test_a_check_that_fails_for_good_cancels_the_response(
    client: Client, api: FakeResponsesAPI, local: bool, cancel_error: int | None
):
    """Here retrieval uses up its attempts while the response runs. The call fails with
    retrieval's error, even when the cancel fails."""
    api.hold = True
    api.cancel_errors = [cancel_error] if cancel_error else []
    params = replace(
        QUICK,
        use_local_activity=local,
        background_retrieval_retry_policy=RetryPolicy(
            backoff_coefficient=1.0, maximum_attempts=2
        ),
    )
    async with started(client, BackgroundAgentWorkflow, params) as handle:
        with pytest.raises(WorkflowFailureError) as raised:
            await result(handle)

    # A local activity's failure arrives bare, a regular one's in an ActivityError.
    error = raised.value.cause
    cause = error.cause if isinstance(error, ActivityError) else error
    assert isinstance(cause, ApplicationError)
    assert cause.type == RUNNING_ERROR_TYPE
    assert response_ids(api.cancels) == ["resp_1"]


async def test_local_activities_wait_for_the_response_in_workflow_timers(
    client: Client, api: FakeResponsesAPI
):
    params = replace(QUICK, use_local_activity=True)
    async with started(client, BackgroundAgentWorkflow, params) as handle:
        assert await result(handle) == "Done."
        timers = [
            event
            async for event in handle.fetch_history_events()
            if event.event_type == EventType.EVENT_TYPE_TIMER_STARTED
        ]
    assert len(api.creates) == 1
    # One timer before each check after the first.
    assert len(timers) == 2


@asynccontextmanager
async def served(api: FakeResponsesAPI) -> AsyncGenerator[str]:
    """``api`` over HTTP, for a Worker in another process."""
    import httpx2

    async def answer(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        request_line, *lines = head.strip().split("\r\n")
        headers = dict(line.lower().split(": ", 1) for line in lines)
        body = await reader.readexactly(int(headers.get("content-length", 0)))
        method, path, _ = request_line.split(" ")
        response = await api.handle(
            httpx2.Request(method, f"http://openai.invalid{path}", content=body)
        )
        writer.write(
            f"HTTP/1.1 {response.status_code} \r\ncontent-type: application/json\r\n"
            "connection: close\r\n"
            f"content-length: {len(response.content)}\r\n\r\n".encode()
            + response.content
        )
        writer.close()

    async with await asyncio.start_server(answer, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/v1"


async def run_worker(address: str, task_queue: str, base_url: str) -> None:
    """Run a Worker until this process is killed."""
    set_default_openai_client(
        AsyncOpenAI(api_key="not-a-real-key", base_url=base_url, max_retries=0)
    )
    client = await Client.connect(
        address, plugins=[OpenAIAgentsPlugin(model_params=QUICK)]
    )
    await new_worker(client, BackgroundAgentWorkflow, task_queue=task_queue).run()


@pytest.mark.timeout(120)
async def test_another_worker_continues_the_response_after_a_crash(
    client: Client, api: FakeResponsesAPI
):
    """A Worker killed while the response runs tells nobody. The ID is in the Workflow
    History, so another Worker checks the same response."""
    api.hold = True
    task_queue = str(uuid.uuid4())
    async with (
        served(api) as base_url,
        AgentEnvironment(model_params=QUICK) as env,
    ):
        client = env.applied_on_client(client)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import asyncio, sys\n"
            f"from {__name__} import run_worker\n"
            "asyncio.run(run_worker(*sys.argv[1:]))",
            client.service_client.config.target_host,
            task_queue,
            base_url,
            cwd=Path(__file__).resolve().parents[1],
        )
        try:
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-crash-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            # The process imports the Agents SDK first.
            await until(lambda: len(api.reads) >= 2, timeout=timedelta(seconds=60))
        finally:
            process.kill()
            await process.wait()

        reads = len(api.reads)
        # Uncached: evicting a workflow that waits in Runner.run makes the Agents SDK
        # log a ContextVar error.
        async with new_worker(
            client,
            BackgroundAgentWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            await until(lambda: len(api.reads) > reads)
            api.release()
            assert await result(handle) == "Done."

    assert len(api.creates) == 1
    assert set(response_ids(api.reads)) == {"resp_1"}
    assert api.cancels == []
