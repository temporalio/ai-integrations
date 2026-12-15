"""Errors that OpenAI sends as events, on a stream or a websocket, after it has accepted
the request."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import pytest
from agents import Agent, OpenAIProvider, Runner
from openai import AsyncOpenAI

from temporalio import workflow
from temporalio.client import Client, WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.contrib.workflow_streams import WorkflowStream
from temporalio.exceptions import ActivityError, ApplicationError
from temporalio.openai_agents import ModelActivityParameters
from temporalio.openai_agents.testing import AgentEnvironment
from tests.helpers import new_worker

if TYPE_CHECKING:
    # Imported where used: the workflow sandbox re-imports this module.
    import httpx2
    from websockets.asyncio.server import ServerConnection


def error_events(error: dict[str, Any]) -> list[dict[str, Any]]:
    """What OpenAI sends when it accepts a request and then finds an error."""
    return [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "gpt-4o",
                "status": "in_progress",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        },
        {"type": "error", "sequence_number": 1, **error},
    ]


@asynccontextmanager
async def http_api(
    events: list[dict[str, Any]], requests: list[Any]
) -> AsyncGenerator[AsyncOpenAI]:
    """A client whose streamed HTTP requests get ``events``."""
    import httpx2

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                for event in events
            ),
        )

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(handle)
    ) as http_client:
        yield AsyncOpenAI(
            api_key="not-a-real-key",
            base_url="https://openai.invalid/v1",
            http_client=http_client,
            max_retries=0,
        )


@asynccontextmanager
async def websocket_api(
    events: list[dict[str, Any]], requests: list[Any]
) -> AsyncGenerator[AsyncOpenAI]:
    """A client whose websocket requests get ``events``."""
    from websockets.asyncio.server import serve

    async def handle(connection: ServerConnection) -> None:
        async for message in connection:
            requests.append(json.loads(message))
            for event in events:
                await connection.send(json.dumps(event))

    async with serve(handle, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield AsyncOpenAI(
            api_key="not-a-real-key",
            base_url=f"http://127.0.0.1:{port}/v1",
            max_retries=0,
        )


@workflow.defn
class ModelErrorWorkflow:
    @workflow.init
    def __init__(self, streamed: bool) -> None:  # type: ignore[reportUnusedParameter]
        self.stream = WorkflowStream()

    @workflow.run
    async def run(self, streamed: bool) -> str:
        agent = Agent[None](name="Reader", model="gpt-4o")
        if not streamed:
            return (await Runner.run(agent, "Read this.")).final_output
        result = Runner.run_streamed(agent, "Read this.")
        async for _ in result.stream_events():
            pass
        return result.final_output


TOO_LONG = {
    "error": {"type": "invalid_request_error", "code": "context_length_exceeded"}
}
# The same type, and a status of 400, but a retry on a new connection gets past it.
CONNECTION_LIMIT = {
    "status": 400,
    "error": {
        "type": "invalid_request_error",
        "code": "websocket_connection_limit_reached",
    },
}
SERVER_ERROR = {"error": {"type": "server_error", "code": "server_error"}}


@pytest.mark.parametrize(
    ("websocket", "streamed", "error", "expected_requests"),
    [
        pytest.param(False, True, TOO_LONG, 1, id="http-streamed-too-long"),
        pytest.param(True, False, TOO_LONG, 1, id="websocket-too-long"),
        pytest.param(True, True, TOO_LONG, 1, id="websocket-streamed-too-long"),
        pytest.param(False, True, SERVER_ERROR, 2, id="http-streamed-server-error"),
        pytest.param(True, False, CONNECTION_LIMIT, 2, id="websocket-limit"),
        pytest.param(True, True, CONNECTION_LIMIT, 2, id="websocket-streamed-limit"),
    ],
)
async def test_only_an_input_that_is_too_long_is_final(
    client: Client,
    websocket: bool,
    streamed: bool,
    error: dict[str, Any],
    expected_requests: int,
):
    """The same request gets the same answer, so a retry can't help. Without streaming,
    over HTTP, it is a 400, which isn't retried either."""
    requests: list[Any] = []
    api = websocket_api if websocket else http_api
    async with api(error_events(error), requests) as openai_client:
        async with AgentEnvironment(
            model_provider=OpenAIProvider(
                openai_client=openai_client,
                use_responses=True,
                use_responses_websocket=websocket,
            ),
            model_params=ModelActivityParameters(
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(milliseconds=100), maximum_attempts=2
                ),
                streaming_topic="events",
            ),
        ) as env:
            client = env.applied_on_client(client)
            async with new_worker(client, ModelErrorWorkflow) as worker:
                with pytest.raises(WorkflowFailureError) as err:
                    await client.execute_workflow(
                        ModelErrorWorkflow.run,
                        streamed,
                        id=f"openai-model-error-{uuid.uuid4()}",
                        task_queue=worker.task_queue,
                        execution_timeout=timedelta(seconds=30),
                    )

    assert len(requests) == expected_requests
    assert isinstance(err.value.cause, ActivityError)
    failure = err.value.cause.cause
    assert isinstance(failure, ApplicationError)
    assert failure.type == ("ResponsesWebSocketError" if websocket else "APIError")
    assert failure.non_retryable is (expected_requests == 1)
