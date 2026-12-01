from collections.abc import AsyncIterable
from datetime import timedelta
from typing import Any
from uuid import uuid4

from strands import tool
from strands.types.streaming import StreamEvent

from temporalio import workflow
from temporalio.client import Client
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.worker import Worker
from tests.mock_model import MockModel

# Worker-side sink: the recording model appends the invocation_state of each
# call it receives so the test body can inspect them after the workflow completes.
_RECEIVED: list[dict[str, Any]] = []


class _RecordingModel(MockModel):
    async def stream(
        self,
        *args: Any,
        invocation_state: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        _RECEIVED.append(invocation_state or {})
        async for event in super().stream(
            *args, invocation_state=invocation_state, **kwargs
        ):
            yield event


@tool
def echo(text: str) -> str:
    return text


@workflow.defn
class _InvocationStateWorkflow:
    def __init__(self) -> None:
        self.agent = TemporalAgent(
            model="recording",
            start_to_close_timeout=timedelta(seconds=15),
            tools=[echo],
            system_prompt="You are terse.",
        )

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await self.agent.invoke_async(
            prompt,
            invocation_state={
                "user_key": "user_value",
                "non_json": object(),
                # Caller entries under names the tool executor also stores.
                "model": "fast",
                "system_prompt": "caller's",
            },
        )
        return str(result)


async def test_invocation_state_round_trip(client: Client):
    _RECEIVED.clear()
    task_queue = f"test_invocation_state-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "recording": lambda: _RecordingModel(
                [{"name": "echo", "input": {"text": "hi"}}, "Done!"]
            )
        }
    )

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[_InvocationStateWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        await client.execute_workflow(
            _InvocationStateWorkflow.run,
            "hi",
            id=f"test_invocation_state_{uuid4()}",
            task_queue=task_queue,
        )

    assert len(_RECEIVED) == 2, "model.stream() was not called twice"
    # The serializable key crosses the activity boundary; the non-serializable
    # one is dropped before dispatch (with a debug log).
    first, after_tool_call = _RECEIVED
    assert first.get("user_key") == "user_value"
    assert "non_json" not in first
    # A caller's entry named like the executor's reaches the model as it does
    # natively, until the executor overwrites it.
    assert first.get("model") == "fast"
    assert first.get("system_prompt") == "caller's"

    # Strands' tool executor stores the agent, its model, messages, system
    # prompt and a tool config in the state before each tool call, over the
    # caller's entries of those names. The model call that follows already
    # carries the messages, system prompt and tool specs as its own arguments,
    # so the executor's values are not sent (and not recorded in history).
    assert after_tool_call.get("user_key") == "user_value"
    for key in ("agent", "model", "messages", "system_prompt", "tool_config"):
        assert key not in after_tool_call, key
