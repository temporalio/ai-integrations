import json
import logging
from collections.abc import AsyncIterable
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from strands import ToolContext, tool
from strands.models import Model
from strands.types.streaming import StreamEvent

from temporalio import workflow
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowHistory
from temporalio.contrib.workflow_streams import WorkflowStream
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.strands_agents._temporal_model import _activity_invocation_state
from temporalio.worker import Replayer, Worker
from tests.common import load_history
from tests.mock_model import MockModel

# Worker-side sink: the recording model writes the invocation_state it
# received here so the test body can inspect it after the workflow completes.
_RECEIVED: list[dict[str, Any]] = []


class _RecordingModel(Model):
    def update_config(self, **_model_config: Any) -> None:
        return None

    def get_config(self) -> dict[str, Any]:
        return {}

    def structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
        raise NotImplementedError

    async def stream(
        self,
        *_args: Any,
        invocation_state: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        _RECEIVED.append(invocation_state or {})
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"delta": {"text": "ok"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@workflow.defn
class _InvocationStateWorkflow:
    def __init__(self) -> None:
        self.agent = TemporalAgent(
            model="recording",
            start_to_close_timeout=timedelta(seconds=15),
        )

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await self.agent.invoke_async(
            prompt,
            invocation_state={"user_key": "user_value", "non_json": object()},
        )
        return str(result)


async def test_invocation_state_round_trip(client: Client):
    _RECEIVED.clear()
    task_queue = f"test_invocation_state-{uuid4()}"
    plugin = StrandsPlugin(models={"recording": lambda: _RecordingModel()})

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

    # The serializable key crosses the activity boundary; the non-serializable
    # one is dropped before dispatch (with a debug log).
    assert _RECEIVED, "model.stream() was not called"
    received = _RECEIVED[0]
    assert received.get("user_key") == "user_value"
    assert "non_json" not in received


# Before each tool call, Strands' tool executor writes the agent, its model, its
# messages, its system prompt and a tool config into the invocation's live
# invocation_state, which every later model call shares.


class _ScriptedRecordingModel(MockModel):
    """A ``MockModel`` that records the invocation_state each call receives."""

    received: list[dict[str, Any]] = []

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterable[StreamEvent]:
        _ScriptedRecordingModel.received.append(
            dict(kwargs.get("invocation_state") or {})
        )
        async for event in super().stream(*args, **kwargs):
            yield event


@tool(context=True)
def probe(tool_context: ToolContext) -> str:
    """Report what the live invocation_state holds and add a key of the tool's own."""
    state = tool_context.invocation_state
    agent = state["agent"]
    state["tool_key"] = "tool_value"
    return json.dumps(
        {
            "agent": agent is tool_context.agent,
            "model": state.get("model") is agent.model,
            "messages": state.get("messages") is agent.messages,
            "system_prompt": state.get("system_prompt") == agent.system_prompt,
            "tool_config": [
                spec["toolSpec"]["name"] for spec in state["tool_config"]["tools"]
            ],
            "user_key": state.get("user_key"),
        },
        sort_keys=True,
    )


@workflow.defn
class _ToolCallWorkflow:
    def __init__(self) -> None:
        self.stream = WorkflowStream()

    @workflow.run
    async def run(self, streaming: bool) -> str:
        agent = TemporalAgent(
            model="scripted",
            system_prompt="Answer briefly.",
            tools=[probe],
            start_to_close_timeout=timedelta(seconds=15),
            streaming_topic="events" if streaming else None,
        )
        # The caller's "system_prompt" key has the name of one of the tool
        # executor's keys, and is the caller's own until the executor
        # overwrites it.
        result = await agent.invoke_async(
            "Probe, then answer.",
            invocation_state={
                "user_key": "user_value",
                "system_prompt": "the caller's value",
            },
        )
        return str(result)


def _scripted_plugin() -> StrandsPlugin:
    return StrandsPlugin(
        models={
            "scripted": lambda: _ScriptedRecordingModel(
                [{"name": "probe", "input": {}}, "Done."]
            )
        }
    )


def _model_inputs(history: WorkflowHistory, activity_type: str) -> list[bytes]:
    return [
        event.activity_task_scheduled_event_attributes.input.payloads[0].data
        for event in history.events
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
        and event.activity_task_scheduled_event_attributes.activity_type.name
        == activity_type
    ]


@pytest.mark.parametrize(
    ("streaming", "activity_type"),
    [(False, "invoke_model"), (True, "invoke_model_streaming")],
)
async def test_model_call_after_tool_call_omits_executor_copies(
    client: Client, streaming: bool, activity_type: str
):
    _ScriptedRecordingModel.received.clear()
    task_queue = f"test_invocation_state_tools-{uuid4()}"
    plugin = _scripted_plugin()

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[_ToolCallWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await client.start_workflow(
            _ToolCallWorkflow.run,
            streaming,
            id=f"test_invocation_state_tools_{uuid4()}",
            task_queue=task_queue,
        )
        assert await handle.result() == "Done.\n"

    first, second = _ScriptedRecordingModel.received
    # Before the tool call, the caller's keys cross, including the one named
    # like an executor key.
    assert first == {
        "user_key": "user_value",
        "system_prompt": "the caller's value",
        "request_state": {},
    }
    # After it, the caller's and the tool's keys cross, but not the executor's
    # copies of the conversation, which the model gets as stream() arguments.
    assert second == {
        "user_key": "user_value",
        "tool_key": "tool_value",
        "request_state": {},
    }

    history = await handle.fetch_history()
    inputs = [json.loads(data) for data in _model_inputs(history, activity_type)]
    assert [sorted(i["invocation_state"]) for i in inputs] == [
        ["request_state", "system_prompt", "user_key"],
        ["request_state", "tool_key", "user_key"],
    ]
    # The model call after the tool call still gets the conversation, the system
    # prompt and the tool specs.
    assert inputs[1]["system_prompt"] == "Answer briefly."
    assert [spec["name"] for spec in inputs[1]["tool_specs"]] == ["probe"]
    tool_result = inputs[1]["messages"][-1]["content"][0]["toolResult"]
    # The tool, in the workflow, saw the executor's keys in the live dict.
    assert json.loads(tool_result["content"][0]["text"]) == {
        "agent": True,
        "model": True,
        "messages": True,
        "system_prompt": True,
        "tool_config": ["probe"],
        "user_key": "user_value",
    }

    await Replayer(workflows=[_ToolCallWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


async def test_history_recorded_before_the_fix_replays():
    # Recorded on main at 0a1e531, when the model call after the tool call
    # still carried the tool executor's copies of the conversation. The
    # replayer does not compare activity inputs, so the run replays.
    history = load_history("legacy_tool_executor_invocation_state")
    inputs = [json.loads(data) for data in _model_inputs(history, "invoke_model")]
    assert [sorted(i["invocation_state"]) for i in inputs] == [
        ["request_state", "system_prompt", "user_key"],
        [
            "messages",
            "request_state",
            "system_prompt",
            "tool_config",
            "tool_key",
            "user_key",
        ],
    ]

    await Replayer(
        workflows=[_ToolCallWorkflow], plugins=[_scripted_plugin()]
    ).replay_workflow(history)


def test_executor_copies_left_by_another_agent_are_omitted_without_changing_the_live_dict(
    monkeypatch: pytest.MonkeyPatch,
):
    # Outside a workflow, the debug log about dropped keys needs a plain logger.
    monkeypatch.setattr(workflow, "logger", logging.getLogger(__name__))
    # Agents in a Swarm or Graph share one invocation_state, so a model call can
    # follow another agent's tool call: its copies are left out too.
    other_model = MockModel([])
    live: dict[str, Any] = {
        "agent": object(),
        "model": other_model,
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        "system_prompt": "Answer briefly.",
        "tool_config": {"tools": [], "toolChoice": {"auto": {}}},
        "request_state": {},
        "user_key": "user_value",
    }
    before = dict(live)

    assert _activity_invocation_state(live) == {
        "request_state": {},
        "user_key": "user_value",
    }
    assert live == before
    # With no tool call yet, a caller's keys with those names are sent.
    assert _activity_invocation_state(
        {"messages": "the caller's", "system_prompt": "the caller's"}
    ) == {"messages": "the caller's", "system_prompt": "the caller's"}
