"""Model calls in OpenAI's background mode, which the model activity's retries continue."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import re
import sys
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import pytest
import pytest_asyncio
from agents import (
    Agent,
    ItemHelpers,
    ModelResponse,
    ModelSettings,
    OpenAIChatCompletionsModel,
    OpenAIProvider,
    OpenAIResponsesWSModel,
    Runner,
    Usage,
    set_default_openai_client,
)
from agents.exceptions import ModelBehaviorError
from agents.models import _openai_shared
from openai import AsyncOpenAI

from temporalio import activity, workflow
from temporalio.activity import ActivityCancellationDetails
from temporalio.api.enums.v1 import PendingActivityState
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.openai_agents import (
    ModelActivityParameters,
    OpenAIAgentsPlugin,
    _background_responses,
)
from temporalio.openai_agents._invoke_model_activity import (
    ActivityModelInput,
    ModelActivity,
    ModelTracingInput,
)
from temporalio.openai_agents.testing import AgentEnvironment, ResponseBuilders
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
    # A held response stays in_progress. Otherwise the next read finds it final.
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
        # For the responses that creates start.
        self.hold = False
        self.final = "completed"
        # For every response that fails.
        self.error_code = "server_error"
        # Reads wait for this before they are answered.
        self.answering = asyncio.Event()
        self.answering.set()
        # Status codes to answer the next reads with.
        self.read_errors: list[int] = []
        # How cancels are answered: as OpenAI does, with a 500, or never.
        self.cancel_answer: Literal["as-openai", "error", "never"] = "as-openai"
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

    def add(self, response_id: str, status: str, *, held: bool = False) -> None:
        """A response that an earlier attempt started."""
        self.jobs[response_id] = Job(
            response_id, status, held=held, error_code=self.error_code
        )

    def release(self) -> None:
        """Let every response finish, including any that creates start later."""
        self.hold = False
        for job in self.jobs.values():
            job.held = False

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        import httpx2

        def error(status: int) -> httpx2.Response:
            return httpx2.Response(
                status,
                json={"error": {"message": "error", "type": "error", "code": None}},
            )

        if request.method == "POST" and request.url.path == "/v1/responses":
            body = json.loads(request.content)
            self.creates.append(body)
            created = Job(
                f"resp_{next(self._ids)}",
                held=self.hold,
                final=self.final,
                error_code=self.error_code,
            )
            if not body.get("background"):
                created.status = "completed"
            self.jobs[created.id] = created
            return httpx2.Response(200, json=created.body())
        match = re.fullmatch(r"/v1/responses/([^/]+)(/cancel)?", request.url.path)
        assert match, f"unexpected request {request.method} {request.url.path}"
        job = self.jobs.get(match[1])
        if match[2]:
            self.cancels.append(request)
            if self.cancel_answer == "error":
                return error(500)
            if self.cancel_answer == "never":
                await asyncio.Event().wait()
            if job and job.status in ("queued", "in_progress"):
                job.status = "cancelled"
        else:
            self.reads.append(request)
            await self.answering.wait()
            if self.read_errors:
                return error(self.read_errors.pop(0))
        if job is None:
            return error(404)
        response = httpx2.Response(200, json=job.body())
        # After the answer, so that a read can find a response queued.
        job.advance()
        return response


class FakeTemporalClient:
    """Answers an attempt's DescribeWorkflowExecution as the server would."""

    def __init__(
        self,
        *,
        closed: bool = False,
        state: PendingActivityState.ValueType | None = None,
    ) -> None:
        self.closed = closed
        # The activity's state, None when the server no longer has it pending.
        self.state = state

    def get_workflow_handle(
        self,
        workflow_id: str,  # type: ignore[reportUnusedParameter]
        *,
        run_id: str | None = None,  # type: ignore[reportUnusedParameter]
    ) -> FakeTemporalClient:
        return self

    async def describe(self) -> Any:
        # Another model call that the workflow makes at the same time.
        pending = [SimpleNamespace(activity_id="another", state=SCHEDULED)]
        if self.state is not None:
            # The activity ID is ActivityEnvironment's.
            pending.append(SimpleNamespace(activity_id="test", state=self.state))
        return SimpleNamespace(
            close_time=datetime.now(timezone.utc) if self.closed else None,
            raw_description=SimpleNamespace(pending_activities=pending),
        )


@pytest_asyncio.fixture
async def api(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[FakeResponsesAPI]:
    """A fake Responses API behind the default provider's client, polled quickly."""
    fake = FakeResponsesAPI()
    monkeypatch.setattr(_openai_shared, "_default_openai_client", fake.client)
    monkeypatch.setattr(_background_responses, "_FIRST_POLL", 0.01)
    monkeypatch.setattr(_background_responses, "_LONGEST_POLL", 0.05)
    # A failed read ends the attempt at once, except in the tests of outages.
    monkeypatch.setattr(_background_responses, "_LONGEST_OUTAGE", 0.0)
    yield fake
    await fake.http_client.aclose()


def details(response_id: str) -> tuple[dict[str, str]]:
    """The heartbeat details that record ``response_id``."""
    return ({"background_response_id": response_id},)


def attempt(
    *,
    recorded: str | None = None,
    is_local: bool = False,
    heartbeat_timeout: timedelta | None = None,
    maximum_attempts: int | None = None,
    client: Any = None,
) -> tuple[ActivityEnvironment, list[tuple[Any, ...]]]:
    """An activity environment for one attempt, and the heartbeats it sends.

    It is the first attempt, so ``maximum_attempts=1`` makes it the last. ``recorded`` is
    the response that an earlier attempt recorded. ``client`` stands in for the Temporal
    client that ``activity.client()`` returns.
    """
    env = ActivityEnvironment(client=client)
    env.info = dataclasses.replace(
        env.info,
        heartbeat_details=list(details(recorded)) if recorded else [],
        is_local=is_local,
        heartbeat_timeout=heartbeat_timeout,
        retry_policy=(
            RetryPolicy(maximum_attempts=maximum_attempts) if maximum_attempts else None
        ),
    )
    heartbeats: list[tuple[Any, ...]] = []
    env.on_heartbeat = lambda *details: heartbeats.append(details)
    return env, heartbeats


def model_input(settings: ModelSettings = BACKGROUND) -> ActivityModelInput:
    return ActivityModelInput(
        model_name="gpt-4o",
        input="Review the findings.",
        model_settings=settings,
        tracing=ModelTracingInput.DISABLED,
    )


def start(
    env: ActivityEnvironment, settings: ModelSettings = BACKGROUND
) -> asyncio.Task[ModelResponse]:
    return asyncio.create_task(
        env.run(ModelActivity().invoke_model_activity, model_input(settings))
    )


def response_ids(requests: list[httpx2.Request]) -> list[str]:
    return [request.url.path.split("/")[3] for request in requests]


async def until(
    condition: Callable[[], object], timeout: timedelta = timedelta(seconds=10)
) -> None:
    async def check() -> None:
        assert condition()

    await assert_eventually(check, timeout=timeout, interval=timedelta(milliseconds=10))


@pytest.mark.parametrize(
    "settings",
    [BACKGROUND, ModelSettings(extra_body={"background": True})],
    ids=["extra_args", "extra_body"],
)
async def test_background_call_returns_the_finished_response(
    api: FakeResponsesAPI, settings: ModelSettings
):
    """The activity records the response's ID at once and returns the response when
    it finishes, not the unfinished one that OpenAI answers the request with."""
    env, heartbeats = attempt()
    response = await start(env, settings)

    assert ItemHelpers.extract_text(response.output[0]) == "Done."
    assert [body["background"] for body in api.creates] == [True]
    assert set(response_ids(api.reads)) == {"resp_1"}
    assert heartbeats == [details("resp_1")]
    assert api.cancels == []


async def test_a_prompt_keeps_choosing_the_model(api: FakeResponsesAPI):
    """An agent that names no model leaves the model to its prompt, as the default
    provider's model does."""
    env, _ = attempt()
    await env.run(
        ModelActivity().invoke_model_activity,
        ActivityModelInput(
            model_name=None,
            input="Review the findings.",
            model_settings=BACKGROUND,
            tracing=ModelTracingInput.DISABLED,
            prompt={"id": "pmpt_review"},
        ),
    )

    (body,) = api.creates
    assert body["prompt"] == {"id": "pmpt_review"}
    assert "model" not in body


@pytest.mark.parametrize("status", ["queued", "in_progress", "completed"])
async def test_retry_continues_the_recorded_response(
    api: FakeResponsesAPI, status: str
):
    """A retry waits for the response that an earlier attempt recorded."""
    api.add("resp_earlier", status)
    env, heartbeats = attempt(recorded="resp_earlier")
    response = await start(env)

    assert ItemHelpers.extract_text(response.output[0]) == "Done."
    assert api.creates == []
    assert set(response_ids(api.reads)) == {"resp_earlier"}
    assert heartbeats == [details("resp_earlier")]


@pytest.mark.parametrize(
    "status",
    ["failed", "incomplete", "cancelled", None],
    ids=["failed", "incomplete", "cancelled", "deleted"],
)
async def test_retry_starts_over_when_the_recorded_response_cant_answer(
    api: FakeResponsesAPI, caplog: pytest.LogCaptureFixture, status: str | None
):
    """A recorded response that ended without an answer, or is gone, gets a new
    response, as a retry without background mode does. The log names the old one,
    whose ID the new one's replaces in the heartbeat details."""
    if status:
        api.add("resp_earlier", status)
    env, heartbeats = attempt(recorded="resp_earlier")
    response = await start(env)

    assert ItemHelpers.extract_text(response.output[0]) == "Done."
    assert len(api.creates) == 1
    assert heartbeats == [details("resp_1")]
    assert [
        record.levelname
        for record in caplog.records
        if f"resp_earlier ({status or 'not found'})" in record.getMessage()
    ] == ["WARNING"]


@pytest.mark.parametrize(
    "recorded", [None, "resp_earlier"], ids=["started", "continued"]
)
async def test_the_workflow_cancelling_the_call_cancels_the_response(
    api: FakeResponsesAPI, recorded: str | None
):
    """No retry follows the workflow's cancel, so the response would run unread."""
    api.hold = True
    if recorded:
        api.add(recorded, "in_progress", held=True)
    env, _ = attempt(recorded=recorded)
    task = start(env)
    await until(lambda: api.reads)
    env.cancel(ActivityCancellationDetails(cancel_requested=True))
    with pytest.raises(asyncio.CancelledError):
        await task

    assert response_ids(api.cancels) == [recorded or "resp_1"]


SCHEDULED = PendingActivityState.PENDING_ACTIVITY_STATE_SCHEDULED
CANCEL_REQUESTED = PendingActivityState.PENDING_ACTIVITY_STATE_CANCEL_REQUESTED


@pytest.mark.parametrize(
    ("server", "cancelled"),
    [
        ({"closed": True, "state": SCHEDULED}, True),
        ({}, True),
        ({"state": CANCEL_REQUESTED}, True),
        ({"state": SCHEDULED}, False),
        (None, False),
    ],
    ids=[
        "workflow-closed",
        "activity-ended",
        "activity-cancel-requested",
        "retry-pending",
        "no-answer",
    ],
)
async def test_not_found_asks_the_server_whether_a_retry_follows(
    api: FakeResponsesAPI,
    caplog: pytest.LogCaptureFixture,
    server: dict[str, Any] | None,
    cancelled: bool,
):
    """Core reports a closed workflow, and a timeout that a retry follows, alike as not
    found. The response is cancelled when no retry follows, and left running when the
    server can't say."""
    api.hold = True
    env, _ = attempt(client=None if server is None else FakeTemporalClient(**server))
    task = start(env)
    await until(lambda: api.reads)
    env.cancel(ActivityCancellationDetails(not_found=True))
    with pytest.raises(asyncio.CancelledError):
        await task

    assert response_ids(api.cancels) == (["resp_1"] if cancelled else [])
    assert ("Could not describe the workflow" in caplog.text) is (server is None)


@pytest.mark.parametrize(
    ("reason", "maximum_attempts"),
    [
        (ActivityCancellationDetails(worker_shutdown=True), None),
        # The limit doesn't tell: a paused activity runs again even after its last
        # attempt.
        (ActivityCancellationDetails(paused=True), 1),
        (ActivityCancellationDetails(reset=True), 2),
    ],
    ids=["worker-shutdown", "paused", "reset"],
)
async def test_other_cancels_leave_the_response_for_the_retry(
    api: FakeResponsesAPI,
    reason: ActivityCancellationDetails,
    maximum_attempts: int | None,
):
    """The attempt doesn't ask the server, which would say that the workflow closed."""
    api.hold = True
    env, heartbeats = attempt(
        maximum_attempts=maximum_attempts, client=FakeTemporalClient(closed=True)
    )
    task = start(env)
    await until(lambda: api.reads)
    env.cancel(reason)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert api.cancels == []
    assert heartbeats == [details("resp_1")]


@pytest.mark.parametrize("end", ["failed-read", "worker-shutdown", "reset"])
async def test_the_last_allowed_attempt_cancels_the_response(
    api: FakeResponsesAPI, end: str
):
    """No retry follows, and the server can't say so before the attempt has ended. Only a
    first attempt hears of a reset, which then counts as the first of the limit."""
    api.hold = True
    env, _ = attempt(maximum_attempts=1)
    task = start(env)
    await until(lambda: api.reads)
    if end == "failed-read":
        api.read_errors.append(500)
        with pytest.raises(ApplicationError):
            await task
    else:
        env.cancel(
            ActivityCancellationDetails(reset=True)
            if end == "reset"
            else ActivityCancellationDetails(worker_shutdown=True)
        )
        with pytest.raises(asyncio.CancelledError):
            await task

    assert response_ids(api.cancels) == ["resp_1"]


@pytest.mark.parametrize("answer", ["error", "never"])
async def test_a_cancel_that_fails_changes_nothing_else(
    api: FakeResponsesAPI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    answer: Any,
):
    """The attempt ends with its own error, soon, and the log names the response."""
    monkeypatch.setattr(_background_responses, "_CANCEL_TIMEOUT", 0.1)
    api.hold = True
    api.cancel_answer = answer
    env, _ = attempt(maximum_attempts=1)
    task = start(env)
    await until(lambda: api.reads)
    api.read_errors.append(503)
    with pytest.raises(ApplicationError, match="503"):
        await asyncio.wait_for(task, 5)

    assert "Could not cancel OpenAI background response resp_1" in caplog.text


@pytest.mark.parametrize(
    "recorded", [None, "resp_earlier"], ids=["started", "continued"]
)
async def test_a_short_outage_costs_no_attempt(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch, recorded: str | None
):
    """The response runs on while OpenAI can't answer a read."""
    monkeypatch.setattr(_background_responses, "_LONGEST_OUTAGE", 10.0)
    api.hold = True
    if recorded:
        api.add(recorded, "in_progress", held=True)
    api.read_errors += [500, 429, 503]
    env, _ = attempt(maximum_attempts=1, recorded=recorded)
    task = start(env)
    await until(lambda: len(api.reads) >= 6)
    api.release()

    assert ItemHelpers.extract_text((await task).output[0]) == "Done."
    assert len(api.creates) == (0 if recorded else 1)
    assert api.cancels == []


async def test_one_read_that_is_slow_to_fail_costs_no_attempt(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """As behind a gateway that times out. The read takes longer to fail than an outage
    may last."""
    monkeypatch.setattr(_background_responses, "_LONGEST_OUTAGE", 0.2)
    api.answering.clear()
    api.read_errors.append(504)
    env, _ = attempt(maximum_attempts=1)
    task = start(env)
    await until(lambda: api.reads)
    await asyncio.sleep(0.4)
    api.answering.set()

    assert ItemHelpers.extract_text((await task).output[0]) == "Done."
    assert len(api.creates) == 1
    assert api.cancels == []


async def test_a_lasting_outage_fails_the_attempt(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """So that Temporal shows the error, and the retry policy applies."""
    monkeypatch.setattr(_background_responses, "_LONGEST_OUTAGE", 0.2)
    api.hold = True
    api.read_errors += [503] * 1000
    env, heartbeats = attempt(maximum_attempts=2)
    with pytest.raises(ApplicationError, match="503") as error:
        await asyncio.wait_for(start(env), 5)

    assert not error.value.non_retryable
    assert len(api.reads) > 2
    assert api.cancels == []
    assert heartbeats == [details("resp_1")]


@pytest.mark.parametrize("status", [401, 404])
async def test_an_error_that_stays_ends_the_attempt_at_once(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch, status: int
):
    monkeypatch.setattr(_background_responses, "_LONGEST_OUTAGE", 10.0)
    api.hold = True
    env, _ = attempt()
    task = start(env)
    await until(lambda: api.reads)
    api.read_errors.append(status)
    with pytest.raises(ApplicationError, match=str(status)) as error:
        await asyncio.wait_for(task, 5)

    assert error.value.non_retryable


async def test_a_cancel_is_heard_during_an_outage(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(_background_responses, "_LONGEST_OUTAGE", 10.0)
    api.hold = True
    api.read_errors += [500] * 1000
    env, _ = attempt()
    task = start(env)
    await until(lambda: len(api.reads) > 2)
    env.cancel(ActivityCancellationDetails(cancel_requested=True))
    with pytest.raises(asyncio.CancelledError):
        await task

    assert response_ids(api.cancels) == ["resp_1"]


@pytest.mark.parametrize("end", ["cancel", "failed-read"])
async def test_a_local_activity_cancels_the_response_whenever_it_ends_early(
    api: FakeResponsesAPI, end: str
):
    """A local activity can't heartbeat, so no retry continues its response."""
    api.hold = True
    env, heartbeats = attempt(is_local=True)
    task = start(env)
    await until(lambda: api.reads)
    if end == "cancel":
        env.cancel(ActivityCancellationDetails(timed_out=True))
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        api.read_errors.append(500)
        with pytest.raises(ApplicationError):
            await task

    assert heartbeats == []
    assert response_ids(api.cancels) == ["resp_1"]


@pytest.mark.parametrize(
    "recorded", [None, "resp_earlier"], ids=["started", "continued"]
)
async def test_timer_heartbeats_keep_the_response_id(
    api: FakeResponsesAPI, recorded: str | None
):
    """Each heartbeat replaces the details that the next attempt reads. A retry knows
    the ID before its first read is answered."""
    api.hold = True
    api.answering.clear()
    if recorded:
        api.add(recorded, "in_progress", held=True)
    response_id = recorded or "resp_1"
    env, heartbeats = attempt(
        recorded=recorded, heartbeat_timeout=timedelta(milliseconds=100)
    )
    task = start(env)
    await until(lambda: len(heartbeats) >= 3)
    api.answering.set()
    await until(lambda: len(heartbeats) >= 6)
    api.release()
    await task

    if recorded is None:
        # Until the response has started, there is no ID.
        heartbeats = heartbeats[heartbeats.index(details(response_id)) :]
    assert () not in heartbeats


async def test_reads_and_cancels_repeat_the_request_options(api: FakeResponsesAPI):
    """They go where the create went, and reads ask for the same extra output."""
    api.hold = True
    settings = dataclasses.replace(
        BACKGROUND,
        extra_headers={"x-gateway-key": "gateway"},
        extra_query={"tenant": "a"},
        response_include=["reasoning.encrypted_content"],
    )
    env, _ = attempt()
    task = start(env, settings)
    await until(lambda: api.reads)
    env.cancel(ActivityCancellationDetails(cancel_requested=True))
    with pytest.raises(asyncio.CancelledError):
        await task

    assert api.cancels
    for request in [*api.reads, *api.cancels]:
        assert request.headers["x-gateway-key"] == "gateway"
        assert request.url.params["tenant"] == "a"
    for request in api.reads:
        assert request.url.params.get_list("include[]") == [
            "reasoning.encrypted_content"
        ]


async def test_a_response_cancelled_elsewhere_fails_the_attempt(api: FakeResponsesAPI):
    """The Agents SDK would take it for the answer. The retry starts a new response."""
    api.final = "cancelled"
    env, _ = attempt()
    with pytest.raises(ApplicationError) as error:
        await start(env)

    assert error.value.type == "OpenAIBackgroundResponseCancelled"
    assert not error.value.non_retryable


@pytest.mark.parametrize("final", ["failed", "incomplete"])
async def test_a_failed_response_fails_as_without_background_mode(
    api: FakeResponsesAPI, final: str
):
    api.final = final
    env, _ = attempt()
    with pytest.raises(ModelBehaviorError):
        await start(env)


@pytest.mark.parametrize("code", ["context_length_exceeded", "invalid_prompt"])
@pytest.mark.parametrize(
    "recorded", [None, "resp_earlier"], ids=["started", "recorded"]
)
async def test_an_input_that_openai_refuses_is_final(
    api: FakeResponsesAPI, recorded: str | None, code: str
):
    """The same request gets the same answer, so neither this attempt nor a retry that
    finds the response failed may lead to a new one."""
    api.final = "failed"
    api.error_code = code
    if recorded:
        api.add(recorded, "failed")
    env, _ = attempt(recorded=recorded)
    with pytest.raises(ApplicationError) as error:
        await start(env)

    assert error.value.non_retryable
    assert error.value.type == "ModelBehaviorError"
    assert error.value.message == f"Non retryable OpenAI error code: {code}"
    assert len(api.creates) == (0 if recorded else 1)


@pytest.mark.parametrize("call", ["without-background", "custom-provider"])
async def test_other_calls_are_sent_as_before(api: FakeResponsesAPI, call: str):
    """A custom provider's client is out of reach, so its background call gets
    OpenAI's first answer, as outside Temporal."""
    settings = BACKGROUND if call == "custom-provider" else ModelSettings()
    model_activity = (
        ModelActivity(OpenAIProvider(openai_client=api.client))
        if call == "custom-provider"
        else ModelActivity()
    )
    env, heartbeats = attempt()
    await env.run(model_activity.invoke_model_activity, model_input(settings))

    assert len(api.creates) == 1
    assert api.reads == []
    assert heartbeats == []


@pytest.mark.parametrize(
    "model_class",
    [OpenAIChatCompletionsModel, OpenAIResponsesWSModel],
    ids=["chat-completions", "websocket"],
)
async def test_other_default_models_get_background_as_outside_temporal(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch, model_class: type[Any]
):
    """The websocket model waits for the response itself, and Chat Completions has no
    background mode."""
    if model_class is OpenAIChatCompletionsModel:
        monkeypatch.setattr(_openai_shared, "_use_responses_by_default", False)
    else:
        # The SDK syncs its transport from this flag on every read.
        monkeypatch.setattr(_openai_shared, "_use_responses_websocket_by_default", True)
    models: list[Any] = []

    async def get_response(self: Any, **kwargs: Any) -> ModelResponse:  # type: ignore[reportUnusedParameter]
        models.append(self)
        return ModelResponse(output=[], usage=Usage(), response_id=None)

    monkeypatch.setattr(model_class, "get_response", get_response)
    env, heartbeats = attempt()
    await start(env)

    assert [type(model) for model in models] == [model_class]
    assert api.creates == [] and api.reads == []
    assert heartbeats == []


@workflow.defn
class BackgroundAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = Agent[None](
            name="Reviewer",
            instructions="Review the findings.",
            model="gpt-4o",
            model_settings=BACKGROUND,
        )
        result = await Runner.run(agent, "Review the findings.")
        return result.final_output


async def recorded_on_server(client: Client, handle: WorkflowHandle[Any, Any]) -> Any:
    """The model activity's heartbeat details, as the server holds them."""
    description = await handle.describe()
    pending = description.raw_description.pending_activities
    assert len(pending) == 1
    return await client.data_converter.decode(pending[0].heartbeat_details.payloads)


async def test_another_worker_continues_the_response_after_a_shutdown(
    client: Client, api: FakeResponsesAPI
):
    api.hold = True
    task_queue = str(uuid.uuid4())
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=2),
        )
    ) as env:
        client = env.applied_on_client(client)

        async def recorded() -> None:
            assert await recorded_on_server(client, handle) == list(details("resp_1"))

        # Uncached, as in the streaming shutdown test: evicting a workflow that waits
        # in Runner.run makes the Agents SDK log a ContextVar error.
        async with new_worker(
            client,
            BackgroundAgentWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-shutdown-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            await assert_eventually(recorded)

        reads = len(api.reads)
        async with new_worker(
            client,
            BackgroundAgentWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            await until(lambda: len(api.reads) > reads)
            api.release()
            assert await handle.result() == "Done."

    assert len(api.creates) == 1
    assert set(response_ids(api.reads)) == {"resp_1"}
    assert api.cancels == []


CRASH_PARAMS = ModelActivityParameters(
    start_to_close_timeout=timedelta(seconds=60), heartbeat_timeout=timedelta(seconds=2)
)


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
        address, plugins=[OpenAIAgentsPlugin(model_params=CRASH_PARAMS)]
    )
    await new_worker(client, BackgroundAgentWorkflow, task_queue=task_queue).run()


@pytest.mark.timeout(120)
async def test_another_worker_continues_the_response_after_a_crash(
    client: Client, api: FakeResponsesAPI
):
    """A killed Worker tells nobody. The server misses its heartbeats and gives the
    recorded ID to the retry."""
    api.hold = True
    task_queue = str(uuid.uuid4())
    async with (
        served(api) as base_url,
        AgentEnvironment(model_params=CRASH_PARAMS) as env,
    ):
        client = env.applied_on_client(client)

        async def recorded() -> None:
            assert await recorded_on_server(client, handle) == list(details("resp_1"))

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
            # The process imports the Agents SDK first. By the second read, 3 s after the
            # create, a timer heartbeat has replaced the first one.
            await until(lambda: len(api.reads) >= 2, timeout=timedelta(seconds=60))
            await assert_eventually(recorded)
        finally:
            process.kill()
            await process.wait()

        reads = len(api.reads)
        async with new_worker(
            client,
            BackgroundAgentWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            await until(lambda: len(api.reads) > reads, timeout=timedelta(seconds=20))
            api.release()
            assert await handle.result() == "Done."

    assert len(api.creates) == 1
    assert set(response_ids(api.reads)) == {"resp_1"}
    assert api.cancels == []


async def test_a_retry_after_an_attempt_timeout_continues_the_response(
    client: Client, api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """A timeout reaches the attempt as not found, as the workflow's end would. The
    server has the retry pending, so the attempt leaves the response for it."""
    api.hold = True
    # Why each attempt that ended early ended.
    ended: list[ActivityCancellationDetails | None] = []
    no_attempt_continues = _background_responses._no_attempt_continues

    async def recording(response_id: str) -> bool:
        # Recorded once decided, so that the retry can't finish the response first.
        decided = await no_attempt_continues(response_id)
        ended.append(activity.cancellation_details())
        return decided

    monkeypatch.setattr(_background_responses, "_no_attempt_continues", recording)
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=3),
            heartbeat_timeout=timedelta(seconds=1),
            retry_policy=RetryPolicy(initial_interval=timedelta(milliseconds=200)),
        )
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(client, BackgroundAgentWorkflow) as worker:
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-timeout-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )
            # Core's own timer ends the attempt 5 s after the server's, at the latest.
            await until(lambda: ended, timeout=timedelta(seconds=15))
            first = ended[0]
            assert first is not None and first.not_found
            assert not first.cancel_requested
            api.release()
            assert await handle.result() == "Done."

    assert len(api.creates) == 1
    assert api.cancels == []


@pytest.mark.parametrize(
    ("end", "cancellation_type"),
    [
        ("cancel", ActivityCancellationType.TRY_CANCEL),
        ("cancel", ActivityCancellationType.WAIT_CANCELLATION_COMPLETED),
        ("terminate", ActivityCancellationType.TRY_CANCEL),
    ],
    ids=["try-cancel", "wait-cancellation-completed", "terminate"],
)
async def test_ending_the_workflow_cancels_the_response(
    client: Client,
    api: FakeResponsesAPI,
    end: str,
    cancellation_type: ActivityCancellationType,
):
    """Under TRY_CANCEL, the plugin's default, a cancelled workflow closes before the
    attempt hears of the cancel, and a terminated one never tells it, so the attempt
    finds out from the server at its next heartbeat. With WAIT_CANCELLATION_COMPLETED,
    the workflow closes after the attempt has cancelled the response."""
    api.hold = True
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=2),
            cancellation_type=cancellation_type,
        )
    ) as env:
        client = env.applied_on_client(client)
        # Uncached, as in the shutdown test: a terminated workflow still waits in
        # Runner.run, and evicting it makes the Agents SDK log a ContextVar error.
        async with new_worker(
            client, BackgroundAgentWorkflow, max_cached_workflows=0
        ) as worker:
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-{end}-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )
            await until(lambda: api.reads)
            if end == "cancel":
                await handle.cancel()
            else:
                await handle.terminate()
            with pytest.raises(WorkflowFailureError):
                await handle.result()
            if cancellation_type == ActivityCancellationType.TRY_CANCEL:
                # The attempt hears of the closed workflow at its next heartbeat.
                await until(lambda: api.cancels)
            assert response_ids(api.cancels) == ["resp_1"]


async def test_a_local_activity_waits_for_the_response(
    client: Client, api: FakeResponsesAPI
):
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30), use_local_activity=True
        )
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(client, BackgroundAgentWorkflow) as worker:
            result = await client.execute_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-local-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )

    assert result == "Done."
    assert len(api.creates) == 1
    assert api.reads
    assert api.cancels == []
