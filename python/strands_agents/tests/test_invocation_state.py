import json
import logging
from collections.abc import AsyncIterable
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from strands import Agent, ToolContext, tool
from strands.middleware import InvokeModelStage
from strands.models import Model
from strands.tools import PythonAgentTool
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolResult, ToolUse

from temporalio import workflow
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowHistory
from temporalio.contrib.workflow_streams import WorkflowStream
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.strands_agents._temporal_model import (
    TemporalModel,
    _activity_invocation_state,
)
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


@workflow.defn
class _SecondInvocationWorkflow:
    @workflow.run
    async def run(self, copy_in_middleware: bool) -> str:
        agent = TemporalAgent(
            model="scripted",
            system_prompt="Answer briefly.",
            tools=[probe],
            start_to_close_timeout=timedelta(seconds=15),
        )
        if copy_in_middleware:
            # Middleware may give the model call a shallow copy of the dict.
            agent.add_middleware(
                InvokeModelStage.Input,
                lambda context: context.replace(
                    invocation_state={
                        **context.invocation_state,
                        "middleware_key": "middleware_value",
                    }
                ),
            )
        # The second invocation reuses the dict the first one's tool call wrote
        # its copies into.
        state: dict[str, Any] = {"user_key": "user_value"}
        await agent.invoke_async("Probe, then answer.", invocation_state=state)
        result = await agent.invoke_async("Answer again.", invocation_state=state)
        return str(result)


@pytest.mark.parametrize("copy_in_middleware", [False, True])
async def test_executor_copies_stay_out_of_a_reused_or_copied_dict(
    client: Client, copy_in_middleware: bool
):
    _ScriptedRecordingModel.received.clear()
    task_queue = f"test_invocation_state_reused-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "scripted": lambda: _ScriptedRecordingModel(
                [{"name": "probe", "input": {}}, "Done.", "Again."]
            )
        }
    )

    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[_SecondInvocationWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await client.start_workflow(
            _SecondInvocationWorkflow.run,
            copy_in_middleware,
            id=f"test_invocation_state_reused_{uuid4()}",
            task_queue=task_queue,
        )
        assert await handle.result() == "Again.\n"

    extra = {"middleware_key": "middleware_value"} if copy_in_middleware else {}
    before_tool, after_tool, next_invocation = _ScriptedRecordingModel.received
    assert before_tool == {"user_key": "user_value", "request_state": {}, **extra}
    after = {"user_key": "user_value", "tool_key": "tool_value", "request_state": {}}
    assert after_tool == {**after, **extra}
    assert next_invocation == {**after, **extra}

    history = await handle.fetch_history()
    await Replayer(
        workflows=[_SecondInvocationWorkflow], plugins=[plugin]
    ).replay_workflow(history)


async def _keyword_names(tool_use: ToolUse, **kwargs: Any) -> ToolResult:
    # Strands calls a module-based tool with invocation_state as keyword
    # arguments, so a key the plugin added would reach its signature.
    return {
        "toolUseId": tool_use["toolUseId"],
        "status": "success",
        "content": [{"text": json.dumps(sorted(kwargs))}],
    }


def _keyword_names_tool() -> PythonAgentTool:
    return PythonAgentTool(
        "keyword_names",
        {
            "name": "keyword_names",
            "description": "Report the keyword arguments the tool gets.",
            "inputSchema": {"json": {"type": "object", "properties": {}}},
        },
        _keyword_names,
    )


def _reported_keyword_names(messages: Any) -> list[str]:
    for message in messages:
        for block in message["content"]:
            if "toolResult" in block:
                return json.loads(block["toolResult"]["content"][0]["text"])
    raise AssertionError("no tool result")


@workflow.defn
class _ModuleToolWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        agent = TemporalAgent(
            model="scripted",
            tools=[_keyword_names_tool()],
            start_to_close_timeout=timedelta(seconds=15),
        )
        await agent.invoke_async(
            "Report, then answer.", invocation_state={"user_key": "user_value"}
        )
        return _reported_keyword_names(agent.messages)


async def test_module_based_tool_gets_the_keyword_arguments_strands_gives_it(
    client: Client,
):
    script: list[str | dict[str, Any]] = [
        {"name": "keyword_names", "input": {}},
        "Done.",
    ]
    native = Agent(
        model=MockModel(list(script)),
        tools=[_keyword_names_tool()],
        callback_handler=None,
    )
    await native.invoke_async(
        "Report, then answer.", invocation_state={"user_key": "user_value"}
    )

    task_queue = f"test_invocation_state_module_tool-{uuid4()}"
    plugin = StrandsPlugin(models={"scripted": lambda: MockModel(list(script))})
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[_ModuleToolWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        names = await client.execute_workflow(
            _ModuleToolWorkflow.run,
            id=f"test_invocation_state_module_tool_{uuid4()}",
            task_queue=task_queue,
        )

    assert names == _reported_keyword_names(native.messages)


@pytest.fixture
def plain_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    # Outside a workflow, the debug log about dropped keys needs a plain logger.
    monkeypatch.setattr(workflow, "logger", logging.getLogger(__name__))


@pytest.mark.usefixtures("plain_logger")
def test_executor_copies_left_by_another_agent_are_omitted_without_changing_the_live_dict():
    # Agents in a Swarm or Graph share one invocation_state, so a model call can
    # follow another agent's tool call: its copies are left out too.
    live: dict[str, Any] = {
        "agent": object(),
        "model": TemporalModel("other"),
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


@pytest.mark.usefixtures("plain_logger")
def test_another_kind_of_model_in_the_dict_keeps_the_callers_keys():
    # A caller or a hook can put a model in the dict before any tool runs. Only
    # a TemporalModel, which in a workflow only the executor writes there, is a
    # sign that the names hold its copies.
    assert _activity_invocation_state(
        {
            "model": MockModel([]),
            "messages": "the caller's",
            "system_prompt": "the caller's",
        }
    ) == {"messages": "the caller's", "system_prompt": "the caller's"}


class _Proxy:
    """A value that, like some workflow-sandbox proxies, raises on ``__class__``."""

    def __getattribute__(self, name: str) -> Any:
        if name == "__class__":
            raise ValueError("not available here")
        return super().__getattribute__(name)


@pytest.mark.usefixtures("plain_logger")
@pytest.mark.parametrize("model", [_Proxy, lambda: TemporalModel("other")])
def test_a_value_that_raises_on_class_access_is_dropped_without_failing(
    model: Any,
):
    state: dict[str, Any] = {
        "model": model(),
        "proxy": _Proxy(),
        "user_key": "user_value",
    }
    assert _activity_invocation_state(state) == {"user_key": "user_value"}
