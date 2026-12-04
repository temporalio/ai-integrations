"""Model calls in OpenAI's background mode, which the model activity's retries continue."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import re
import uuid
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from agents import (
    Agent,
    ModelResponse,
    ModelSettings,
    OpenAIChatCompletionsModel,
    OpenAIProvider,
    OpenAIResponsesWSModel,
    Runner,
    Usage,
)
from agents.exceptions import ModelBehaviorError
from agents.models import _openai_shared
from openai import AsyncOpenAI
from openai.types.responses import ResponseOutputMessage, ResponseOutputText

from temporalio import activity, workflow
from temporalio.activity import ActivityCancellationDetails
from temporalio.api.enums.v1 import PendingActivityState
from temporalio.client import Client, WorkflowFailureError, WorkflowHandle
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.openai_agents import ModelActivityParameters, _background_responses
from temporalio.openai_agents._invoke_model_activity import (
    ActivityModelInput,
    ModelActivity,
    ModelTracingInput,
)
from temporalio.openai_agents.testing import AgentEnvironment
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
                    {
                        "type": "message",
                        "id": f"msg_{self.id}",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "Done.", "annotations": []}
                        ],
                    }
                ]
                if completed
                else []
            ),
            "error": (
                {"code": "server_error", "message": "The response failed."}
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
        # Status codes to answer the next reads with.
        self.read_errors: list[int] = []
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
        self.jobs[response_id] = Job(response_id, status, held=held)

    def release(self) -> None:
        """Let every response finish, including any that creates start later."""
        self.hold = False
        for job in self.jobs.values():
            job.held = False

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        import httpx2

        def error(status: int) -> httpx2.Response:
            return httpx2.Response(
                status,
                json={"error": {"message": "error", "type": "error", "code": None}},
            )

        if request.method == "POST" and request.url.path == "/v1/responses":
            body = json.loads(request.content)
            self.creates.append(body)
            created = Job(f"resp_{next(self._ids)}", held=self.hold, final=self.final)
            if not body.get("background"):
                created.status = "completed"
            self.jobs[created.id] = created
            return httpx2.Response(200, json=created.body())
        match = re.fullmatch(r"/v1/responses/([^/]+)(/cancel)?", request.url.path)
        assert match, f"unexpected request {request.method} {request.url.path}"
        job = self.jobs.get(match[1])
        if match[2]:
            self.cancels.append(request)
            if job and job.status in ("queued", "in_progress"):
                job.status = "cancelled"
        else:
            self.reads.append(request)
            if self.read_errors:
                return error(self.read_errors.pop(0))
            if job:
                job.advance()
        if job is None:
            return error(404)
        return httpx2.Response(200, json=job.body())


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
        # The activity ID is ActivityEnvironment's.
        pending = [SimpleNamespace(activity_id="test", state=self.state)]
        return SimpleNamespace(
            close_time=datetime.now(timezone.utc) if self.closed else None,
            raw_description=SimpleNamespace(
                pending_activities=pending if self.state is not None else []
            ),
        )


@pytest_asyncio.fixture
async def api(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[FakeResponsesAPI]:
    """A fake Responses API behind the default provider's client, polled quickly."""
    fake = FakeResponsesAPI()
    monkeypatch.setattr(_openai_shared, "_default_openai_client", fake.client)
    monkeypatch.setattr(_background_responses, "_FIRST_POLL", 0.01)
    monkeypatch.setattr(_background_responses, "_LONGEST_POLL", 0.05)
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
    client: Any = None,
) -> tuple[ActivityEnvironment, list[tuple[Any, ...]]]:
    """An activity environment for one attempt, and the heartbeats it sends.

    ``recorded`` is the response that an earlier attempt recorded. ``client`` stands in
    for the Temporal client that ``activity.client()`` returns.
    """
    env = ActivityEnvironment(client=client)
    env.info = dataclasses.replace(
        env.info,
        heartbeat_details=list(details(recorded)) if recorded else [],
        is_local=is_local,
        heartbeat_timeout=heartbeat_timeout,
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


def output_text(response: ModelResponse) -> str:
    (message,) = response.output
    assert isinstance(message, ResponseOutputMessage)
    (content,) = message.content
    assert isinstance(content, ResponseOutputText)
    return content.text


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

    assert output_text(response) == "Done."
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

    assert output_text(response) == "Done."
    assert api.creates == []
    assert set(response_ids(api.reads)) == {"resp_earlier"}
    assert heartbeats == [details("resp_earlier")]


@pytest.mark.parametrize(
    "status",
    ["failed", "incomplete", "cancelled", None],
    ids=["failed", "incomplete", "cancelled", "deleted"],
)
async def test_retry_starts_over_when_the_recorded_response_cant_answer(
    api: FakeResponsesAPI, status: str | None
):
    """A recorded response that ended without an answer, or is gone, gets a new
    response, as a retry without background mode does."""
    if status:
        api.add("resp_earlier", status)
    env, heartbeats = attempt(recorded="resp_earlier")
    response = await start(env)

    assert output_text(response) == "Done."
    assert len(api.creates) == 1
    assert heartbeats == [details("resp_1")]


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
    "reason",
    [
        ActivityCancellationDetails(worker_shutdown=True),
        ActivityCancellationDetails(paused=True),
        ActivityCancellationDetails(reset=True),
    ],
    ids=["worker-shutdown", "paused", "reset"],
)
async def test_other_cancels_leave_the_response_for_the_retry(
    api: FakeResponsesAPI, reason: ActivityCancellationDetails
):
    """The attempt doesn't ask the server, which would say that the workflow closed."""
    api.hold = True
    env, heartbeats = attempt(client=FakeTemporalClient(closed=True))
    task = start(env)
    await until(lambda: api.reads)
    env.cancel(reason)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert api.cancels == []
    assert heartbeats == [details("resp_1")]


async def test_a_failed_read_fails_the_attempt_and_leaves_the_response(
    api: FakeResponsesAPI,
):
    api.hold = True
    env, heartbeats = attempt()
    task = start(env)
    await until(lambda: api.reads)
    api.read_errors.append(500)
    with pytest.raises(ApplicationError) as error:
        await task

    assert not error.value.non_retryable
    assert api.cancels == []
    assert heartbeats == [details("resp_1")]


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
    """Each heartbeat replaces the details that the next attempt reads."""
    api.hold = True
    if recorded:
        api.add(recorded, "in_progress", held=True)
    response_id = recorded or "resp_1"
    env, heartbeats = attempt(
        recorded=recorded, heartbeat_timeout=timedelta(milliseconds=100)
    )
    task = start(env)
    await until(lambda: heartbeats.count(details(response_id)) >= 3)
    api.release()
    await task

    assert () not in heartbeats[heartbeats.index(details(response_id)) :]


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
