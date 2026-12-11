"""Sub-agents inherit the activity seams.

Deep Agents builds sub-agents as separate graphs, but they inherit the parent's
``model`` object and tools by default. Because the plugin substitutes the model
*object*, every sub-agent's model call routes through an activity without any
per-sub-agent wiring. This runs a real agent configured with a sub-agent and
asserts model calls still land on the activity seam.

The exact number of hops depends on ``deepagents`` internals we do not pin, so
the assertion is the robust invariant: the configured agent runs and at least one
model call went through an activity.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest

from temporalio.testing import WorkflowEnvironment

pytest.importorskip("deepagents")
pytest.importorskip("langchain_core")

from temporalio import workflow  # noqa: E402
from temporalio.api.common.v1 import WorkflowExecution  # noqa: E402
from temporalio.api.workflowservice.v1 import (
    ResetWorkflowExecutionRequest,  # noqa: E402
)
from temporalio.client import WorkflowHistory  # noqa: E402
from temporalio.worker import Replayer, Worker  # noqa: E402
from temporalio.workflow import NondeterminismError  # noqa: E402
from tests.helpers.deepagents import count_scheduled_activities  # noqa: E402

# Resolve framework symbols through the imported module to avoid confusing
# the top-level package with this same-named test directory.
create_deep_agent = pytest.importorskip("deepagents").create_deep_agent
StateBackend = pytest.importorskip("deepagents.backends").StateBackend
SummarizationMiddleware = pytest.importorskip(
    "deepagents.middleware"
).SummarizationMiddleware

with workflow.unsafe.imports_passed_through():
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import AIMessage

    from temporalio.deepagents import DeepAgentsPlugin
    from temporalio.deepagents.testing import FakeModel, mock_model_provider
    from tests.helpers.deepagents_tools import ask_expert, current_time

INVOKE_MODEL = "deepagents.invoke_model"


@workflow.defn
class SubAgentWorkflow:
    @workflow.run
    async def run(self, question: str) -> str:
        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-5",
            system_prompt="You coordinate research.",
            subagents=[
                {
                    "name": "researcher",
                    "description": "Researches a topic in depth.",
                    "system_prompt": "You research topics.",
                }
            ],
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]}
        )
        return result["messages"][-1].content


@pytest.mark.asyncio
async def test_subagent_calls_route_to_activities(env: WorkflowEnvironment) -> None:
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(["Coordinated answer."]),
    )
    async with Worker(
        env.client,
        task_queue="da-subagent",
        workflows=[SubAgentWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            SubAgentWorkflow.run,
            "Investigate the topic.",
            id=f"da-subagent-{uuid.uuid4()}",
            task_queue="da-subagent",
        )
        out = await handle.result()

    assert out
    counts = await count_scheduled_activities(handle)
    # A model instance shared with the sub-agent means model calls are activities.
    assert counts[INVOKE_MODEL] >= 1, counts


# ---------------------------------------------------------------------------
# Parallel sub-agents keep their own model results on replay
# ---------------------------------------------------------------------------
#
# Every model call is the same Activity type and Temporal does not compare
# Activity inputs on replay, so with sequence Activity ids a recorded result is
# matched by position. If a change alters the order in which two parallel
# sub-agents schedule their model calls, replay must fail loudly instead of
# handing each sub-agent the other's recorded answer.


def _lanes_tasks(
    description_a: str, description_b: str, subagents: tuple[str, str] = ("a", "b")
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "id": "task-a",
                "args": {"description": description_a, "subagent_type": subagents[0]},
            },
            {
                "name": "task",
                "id": "task-b",
                "args": {"description": description_b, "subagent_type": subagents[1]},
            },
        ],
    )


# With the same task text for both sub-agents, only the sub-agent's name tells
# their model calls apart.
_LANES_TASK_TEXT = {
    "different": ("Ask lane a.", "Ask lane b."),
    "same": ("Ask a lane.", "Ask a lane."),
    # Large enough that Deep Agents' filesystem middleware evicts each task
    # prompt to a file named with ``uuid4`` and puts that path in the message.
    "oversized": ("Ask lane a. " * 25000, "Ask lane b. " * 25000),
    # Both tasks go to one sub-agent with the same text: only the tool call
    # that started each one tells them apart.
    "identical": ("Ask a lane.", "Ask a lane."),
    # Both tasks go to one sub-agent and differ only in a UUID the caller
    # supplies.
    "customers": (
        "Look up customer 11111111-1111-4111-8111-111111111111.",
        "Look up customer 22222222-2222-4222-8222-222222222222.",
    ),
}
# The sub-agents the two tasks go to, when not lanes a and b.
_LANES_SUBAGENTS = {"customers": ("b", "b"), "identical": ("b", "b")}
# Replay is promised within a major, so this 0.x history stays in that scope.
REPLAY_MAJOR = 0
_HISTORIES = Path(__file__).parent / "histories" / f"{REPLAY_MAJOR}.x"
_LANES_HISTORY = _HISTORIES / "parallel_subagents_sequence_ids.json"
_PATCH_ID = "deepagents.parallel-model-call-lanes"


def _lanes_provider(task_text: str = "different") -> Any:
    """A model provider with one script per model name, so lanes stay apart."""
    scripts: dict[str, list[Any]] = {
        "fake:main": [
            _lanes_tasks(
                *_LANES_TASK_TEXT[task_text],
                _LANES_SUBAGENTS.get(task_text, ("a", "b")),
            ),
            "Both answered.",
        ],
        "fake:a": ["A-answer"],
        "fake:b": ["B-answer"],
    }
    cursors: dict[str, int] = {}

    def provider(name: str) -> FakeModel:
        i = cursors.get(name, 0)
        cursors[name] = i + 1
        script = scripts[name]
        return FakeModel([script[i % len(script)]])

    return provider


class _LaneAWaitsForB(AgentMiddleware):
    """Main-agent middleware: when ``wait``, task a starts only once lane b's model call is in flight.

    Stands in for any change that reorders parallel sub-agents' model calls (a
    LangGraph or Deep Agents upgrade, an ``await`` added in middleware). It
    adds no command of its own.
    """

    def __init__(self, wait: bool) -> None:
        super().__init__()
        self.wait = wait
        self.b_started = False

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if self.wait and request.tool_call["id"] == "task-a":
            await workflow.wait_condition(lambda: self.b_started)
        return await handler(request)


class _MarkLaneBStarted(AgentMiddleware):
    """Lane b's middleware: tells the main agent's middleware its model call started."""

    def __init__(self, gate: _LaneAWaitsForB) -> None:
        super().__init__()
        self.gate = gate

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self.gate.b_started = True
        return await handler(request)


async def _run_lanes(reorder: bool) -> list[str]:
    gate = _LaneAWaitsForB(wait=reorder)
    agent = create_deep_agent(
        model="fake:main",
        subagents=[
            {
                "name": "a",
                "description": "Lane a.",
                "system_prompt": "Answer.",
                "model": "fake:a",
            },
            {
                "name": "b",
                "description": "Lane b.",
                "system_prompt": "Answer.",
                "model": "fake:b",
                "middleware": [_MarkLaneBStarted(gate)],
            },
        ],
        middleware=[gate],
    )
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Ask both lanes."}]}
    )
    return sorted(
        f"{m.tool_call_id}={m.content}" for m in result["messages"] if m.type == "tool"
    )


@workflow.defn(name="ParallelLanesWorkflow")
class ParallelLanesWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_lanes(reorder=False)


@workflow.defn(name="ParallelLanesWorkflow")
class ReorderedParallelLanesWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_lanes(reorder=True)


@workflow.defn
class SingleAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = create_deep_agent(model="fake:main")
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Just answer."}]}
        )
        return str(result["messages"][-1].content)


async def _replay(workflow_cls: type, history: WorkflowHistory) -> None:
    # Replay never calls the model; the provider only satisfies the plugin.
    plugin = DeepAgentsPlugin(model_provider=_lanes_provider())
    await Replayer(workflows=[workflow_cls], plugins=[plugin]).replay_workflow(history)


async def _model_ids_and_markers(handle: Any) -> tuple[list[str], list[str]]:
    ids, markers = [], []
    async for event in handle.fetch_history_events():
        if event.HasField("activity_task_scheduled_event_attributes"):
            attrs = event.activity_task_scheduled_event_attributes
            if attrs.activity_type.name == INVOKE_MODEL:
                ids.append(attrs.activity_id)
        if event.HasField("marker_recorded_event_attributes"):
            details = event.marker_recorded_event_attributes.details
            markers += [p.data.decode() for v in details.values() for p in v.payloads]
    return ids, markers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_text", ["different", "same", "identical", "oversized", "customers"]
)
async def test_reordered_parallel_subagents_fail_replay(
    env: WorkflowEnvironment, task_text: str
) -> None:
    """Overlapping calls are named by their stable lane, so a reorder fails replay.

    Large prompts may be offloaded to randomly named files; lane ids remain
    stable because they do not include prompt or file content.
    """
    async with Worker(
        env.client,
        task_queue=f"da-parallel-lanes-{task_text}",
        workflows=[ParallelLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_lanes_provider(task_text))],
    ):
        handle = await env.client.start_workflow(
            ParallelLanesWorkflow.run,
            id=f"da-parallel-lanes-{uuid.uuid4()}",
            task_queue=f"da-parallel-lanes-{task_text}",
        )
        answer_a = "B-answer" if task_text in ("customers", "identical") else "A-answer"
        assert await handle.result() == [f"task-a={answer_a}", "task-b=B-answer"]
        history = await handle.fetch_history()
    await _replay(ParallelLanesWorkflow, history)
    with pytest.raises(NondeterminismError, match="Activity id"):
        await _replay(ReorderedParallelLanesWorkflow, history)

    ids, markers = await _model_ids_and_markers(handle)
    # The overlap recorded the patch marker (so the sequential test's check
    # for its absence can see one).
    assert [m for m in markers if _PATCH_ID in m]
    # The second of the two overlapping lane calls is named; sequential calls
    # are not.
    assert [i.startswith("deepagents.model:") for i in ids] == [
        False,
        False,
        True,
        False,
    ]


@pytest.mark.asyncio
async def test_parallel_call_lane_identity_is_replay_stable_across_runs(
    env: WorkflowEnvironment,
) -> None:
    histories = []
    named_ids = []
    async with Worker(
        env.client,
        task_queue="da-parallel-run-scoped-ids",
        workflows=[ParallelLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_lanes_provider())],
    ):
        for _ in range(2):
            handle = await env.client.start_workflow(
                ParallelLanesWorkflow.run,
                id=f"da-parallel-run-scoped-ids-{uuid.uuid4()}",
                task_queue="da-parallel-run-scoped-ids",
            )
            assert await handle.result() == ["task-a=A-answer", "task-b=B-answer"]
            histories.append(await handle.fetch_history())
            ids, _ = await _model_ids_and_markers(handle)
            named_ids.append([i for i in ids if i.startswith("deepagents.model:")])

    assert len(named_ids[0]) == len(named_ids[1]) == 1
    assert named_ids[0] == named_ids[1]
    for history in histories:
        await _replay(ParallelLanesWorkflow, history)


@pytest.mark.asyncio
async def test_parallel_call_lane_identity_survives_workflow_reset(
    env: WorkflowEnvironment,
) -> None:
    workflow_id = f"da-parallel-reset-{uuid.uuid4()}"
    task_queue = "da-parallel-reset"
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[ParallelLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_lanes_provider())],
    ):
        handle = await env.client.start_workflow(
            ParallelLanesWorkflow.run, id=workflow_id, task_queue=task_queue
        )
        assert await handle.result() == ["task-a=A-answer", "task-b=B-answer"]
        original_ids, _ = await _model_ids_and_markers(handle)
        history = await handle.fetch_history()

    first_task = next(
        event.event_id
        for event in history.events
        if event.HasField("workflow_task_completed_event_attributes")
    )
    reset = await env.client.workflow_service.reset_workflow_execution(
        ResetWorkflowExecutionRequest(
            namespace=env.client.namespace,
            workflow_execution=WorkflowExecution(workflow_id=workflow_id),
            reason="Verify replay-stable model lanes",
            workflow_task_finish_event_id=first_task,
            request_id=str(uuid.uuid4()),
        )
    )
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[ParallelLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_lanes_provider())],
    ):
        reset_handle = env.client.get_workflow_handle(workflow_id, run_id=reset.run_id)
        assert await reset_handle.result() == ["task-a=A-answer", "task-b=B-answer"]
        reset_ids, _ = await _model_ids_and_markers(reset_handle)
        reset_history = await reset_handle.fetch_history()

    assert [i for i in original_ids if i.startswith("deepagents.model:")] == [
        i for i in reset_ids if i.startswith("deepagents.model:")
    ]
    await _replay(ParallelLanesWorkflow, reset_history)


@pytest.mark.asyncio
async def test_sequential_model_calls_keep_sequence_ids(
    env: WorkflowEnvironment,
) -> None:
    async with Worker(
        env.client,
        task_queue="da-single-agent",
        workflows=[SingleAgentWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=mock_model_provider(["Done."]))],
    ):
        handle = await env.client.start_workflow(
            SingleAgentWorkflow.run,
            id=f"da-single-agent-{uuid.uuid4()}",
            task_queue="da-single-agent",
        )
        assert await handle.result() == "Done."
    ids, markers = await _model_ids_and_markers(handle)
    assert ids == ["1"]
    assert not [m for m in markers if _PATCH_ID in m]


@pytest.mark.asyncio
async def test_sequence_id_history_still_replays() -> None:
    """A history recorded before ``deepagents.parallel-model-call-lanes`` replays.

    Fixture provenance: ``ParallelLanesWorkflow`` run on a local dev server with
    ai-integrations ``main`` at 63d7aec, whose model Activities all have
    sequence ids. Delete this test and the fixture together when the patch id
    goes through ``workflow.deprecate_patch``.
    """
    history = WorkflowHistory.from_json("parallel-lanes", _LANES_HISTORY.read_text())
    await _replay(ParallelLanesWorkflow, history)


# Summarization offloads a sub-agent's older messages to a history file whose
# name and ``## Summarized at <now>`` heading change on every run; an unchanged
# workflow whose sub-agent read that file back must still replay.
_HISTORY_FILE = re.compile(r"/conversation_history/session_[0-9a-f]{32}\.md")


class _ReadsSummarizedHistory(FakeModel):
    """Lists files until summarization offloads its history, reads that file, then answers."""

    answer: str = ""

    def __init__(self, answer: str) -> None:
        super().__init__(["unused"], answer=answer)

    def _respond(self, messages: list[Any]) -> AIMessage:
        if any(
            m.type == "tool" and "Summarized at" in str(m.content) for m in messages
        ):
            return AIMessage(content=self.answer)
        paths = [p for m in messages for p in _HISTORY_FILE.findall(str(m.content))]
        tool_call_id = f"call-{uuid.uuid4().hex[:8]}"
        if paths:
            call = {"name": "read_file", "args": {"file_path": paths[0]}}
        else:
            call = {"name": "ls", "args": {"path": "/"}}
        return AIMessage(content="", tool_calls=[{**call, "id": tool_call_id}])

    def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(generations=[ChatGeneration(message=self._respond(messages))])

    async def _agenerate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        return self._generate(messages)


def _summarized_lanes_provider() -> Any:
    main_calls = 0

    def provider(name: str) -> FakeModel:
        nonlocal main_calls
        if name == "fake:main":
            main_calls += 1
            if main_calls == 1:
                return FakeModel([_lanes_tasks("Ask lane a.", "Ask lane b.")])
            return FakeModel(["Both answered."])
        if name == "fake:summarizer":
            return FakeModel(["Listed the root."])
        return _ReadsSummarizedHistory(f"{name}-answer")

    return provider


# ---------------------------------------------------------------------------
# Lanes whose transcripts do not replay identically, or cannot be told apart
# ---------------------------------------------------------------------------


class _ReadBackOrder(AgentMiddleware):
    """Orders the lanes' first model calls after they read their history back.

    Lane ``first`` makes that call first; the other lane waits for it to start,
    so its own call overlaps it whichever lane's Activities finished first.
    Decided from the model's own tool calls, which replay from history.
    """

    def __init__(self, lane: str, first: str, started: dict[str, bool]) -> None:
        super().__init__()
        self.lane, self.first, self.started = lane, first, started

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if _read_back(request.messages) and not self.started.get(self.lane):
            if self.lane != self.first:
                await workflow.wait_condition(
                    lambda: bool(self.started.get(self.first))
                )
            self.started[self.lane] = True
        return await handler(request)


def _read_back(messages: list[Any]) -> bool:
    return any(
        call.get("name") == "read_file"
        and "conversation_history" in str(call.get("args"))
        for m in messages
        if m.type == "ai"
        for call in getattr(m, "tool_calls", None) or []
    )


async def _run_summarized_lanes(first: str) -> list[str]:
    started: dict[str, bool] = {}

    def lane(name: str) -> dict[str, Any]:
        return {
            "name": name,
            "description": f"Lane {name}.",
            "system_prompt": "Answer.",
            "model": f"fake:{name}",
            "middleware": [
                SummarizationMiddleware(
                    "fake:summarizer",
                    backend=StateBackend(),
                    trigger=("messages", 8),
                    keep=("messages", 2),
                ),
                _ReadBackOrder(name, first, started),
            ],
        }

    agent = create_deep_agent(model="fake:main", subagents=[lane("a"), lane("b")])
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Ask both lanes."}]}
    )
    return sorted(
        f"{m.tool_call_id}={m.content}" for m in result["messages"] if m.type == "tool"
    )


@workflow.defn(name="SummarizedLanesReadBackWorkflow")
class SummarizedLanesReadBackWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_summarized_lanes(first="a")


@pytest.mark.asyncio
async def test_lanes_stay_named_after_reading_summarized_history(
    env: WorkflowEnvironment,
) -> None:
    """A lane that read its summarized history back still names its calls.

    What that read returns differs on replay (the middleware writes the file
    under a new name, with a new ``## Summarized at`` heading); the names do
    not depend on it, so the run replays and a later reorder is still caught.
    """
    async with Worker(
        env.client,
        task_queue="da-summarized-read-back",
        workflows=[SummarizedLanesReadBackWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_summarized_lanes_provider())],
    ):
        handle = await env.client.start_workflow(
            SummarizedLanesReadBackWorkflow.run,
            id=f"da-summarized-read-back-{uuid.uuid4()}",
            task_queue="da-summarized-read-back",
        )
        assert await handle.result() == [
            "task-a=fake:a-answer",
            "task-b=fake:b-answer",
        ]
        history = await handle.fetch_history()

    # Lane b's call after its read-back waits for lane a's to start, so it
    # overlaps it and is named.
    named_inputs = [
        b"".join(
            p.data for p in e.activity_task_scheduled_event_attributes.input.payloads
        )
        for e in history.events
        if e.HasField("activity_task_scheduled_event_attributes")
        and e.activity_task_scheduled_event_attributes.activity_id.startswith(
            'deepagents.model:["b","task-b"]'
        )
    ]
    assert [data for data in named_inputs if b"## Summarized at" in data]
    await Replayer(
        workflows=[SummarizedLanesReadBackWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_summarized_lanes_provider())],
    ).replay_workflow(history)


def _clock_lanes_provider() -> Any:
    def ask_clock(call_id: str) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"name": "current_time", "id": call_id, "args": {}}],
        )

    return _scripted_provider(
        {
            "fake:main": [_lanes_tasks("Ask lane a.", "Ask lane b."), "Both answered."],
            "fake:a": [ask_clock("clock-a"), "A-answer"],
            "fake:b": [ask_clock("clock-b"), "B-answer"],
        }
    )


def _scripted_provider(scripts: dict[str, list[Any]]) -> Any:
    cursors: dict[str, int] = {}

    def provider(name: str) -> FakeModel:
        i = cursors.get(name, 0)
        cursors[name] = i + 1
        return FakeModel([scripts[name][i % len(scripts[name])]])

    return provider


@workflow.defn
class ClockLanesWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        def lane(name: str) -> dict[str, Any]:
            return {
                "name": name,
                "description": f"Lane {name}.",
                "system_prompt": "Answer.",
                "model": f"fake:{name}",
                "tools": [current_time],
            }

        agent = create_deep_agent(model="fake:main", subagents=[lane("a"), lane("b")])
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Ask both lanes."}]}
        )
        return sorted(
            f"{m.tool_call_id}={m.content}"
            for m in result["messages"]
            if m.type == "tool"
        )


@pytest.mark.asyncio
async def test_parallel_subagents_with_a_clock_tool_replay(
    env: WorkflowEnvironment,
) -> None:
    """Tool results that read differently on replay do not fail an unchanged run.

    Each lane asks a tool for the time, and the lanes' calls after that overlap.
    With no workflow cache every workflow task replays the run so far, so the
    run only completes if its own replays pass.
    """
    async with Worker(
        env.client,
        task_queue="da-clock-lanes",
        workflows=[ClockLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_clock_lanes_provider())],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            ClockLanesWorkflow.run,
            id=f"da-clock-lanes-{uuid.uuid4()}",
            task_queue="da-clock-lanes",
        )
        assert await handle.result() == ["task-a=A-answer", "task-b=B-answer"]
        history = await handle.fetch_history()
    ids, _ = await _model_ids_and_markers(handle)
    assert [i for i in ids if i.startswith("deepagents.model:")]
    await Replayer(
        workflows=[ClockLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_clock_lanes_provider())],
    ).replay_workflow(history)


class _ExpertCallsWait(AgentMiddleware):
    """Lane a: when ``wait``, tool call e1 runs only once e2's has started."""

    def __init__(self, wait: bool) -> None:
        super().__init__()
        self.wait = wait
        self.e2_started = False

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if request.tool_call["id"] == "e2":
            self.e2_started = True
        if self.wait and request.tool_call["id"] == "e1":
            await workflow.wait_condition(lambda: self.e2_started)
        return await handler(request)


def _expert_provider() -> Any:
    same_question = {"name": "ask_expert", "args": {"question": "Same?"}}
    return _scripted_provider(
        {
            "fake:main": [_lanes_tasks("Ask lane a.", "Ask lane b."), "Both answered."],
            "fake:a": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {**same_question, "id": "e1"},
                        {**same_question, "id": "e2"},
                    ],
                ),
                "A-answer",
            ],
            "fake:b": ["B-answer"],
            "fake:expert": ["E-first", "E-second"],
        }
    )


async def _run_expert_lanes(reorder: bool) -> list[str]:
    agent = create_deep_agent(
        model="fake:main",
        subagents=[
            {
                "name": "a",
                "description": "Lane a.",
                "system_prompt": "Answer.",
                "model": "fake:a",
                "tools": [ask_expert],
                "middleware": [_ExpertCallsWait(reorder)],
            },
            {
                "name": "b",
                "description": "Lane b.",
                "system_prompt": "Answer.",
                "model": "fake:b",
            },
        ],
    )
    result = await agent.ainvoke({"messages": [{"role": "user", "content": "Go."}]})
    return [str(m.content) for m in result["messages"] if m.type == "tool"]


@workflow.defn(name="ExpertLanesWorkflow")
class ExpertLanesWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_expert_lanes(reorder=False)


@workflow.defn(name="ExpertLanesWorkflow")
class ReorderedExpertLanesWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_expert_lanes(reorder=True)


@pytest.mark.asyncio
async def test_reordered_tool_calls_inside_a_subagent_fail_replay(
    env: WorkflowEnvironment,
) -> None:
    """Two identical tool calls inside one sub-agent, each calling the model.

    Their model calls are told apart by the tool call each runs under, nested
    in the ``task`` call that started the sub-agent.
    """
    async with Worker(
        env.client,
        task_queue="da-expert-lanes",
        workflows=[ExpertLanesWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_expert_provider())],
    ):
        handle = await env.client.start_workflow(
            ExpertLanesWorkflow.run,
            id=f"da-expert-lanes-{uuid.uuid4()}",
            task_queue="da-expert-lanes",
        )
        await handle.result()
        history = await handle.fetch_history()
    ids, _ = await _model_ids_and_markers(handle)
    assert 'deepagents.model:["a","task-a","e2"]:1' in ids, ids

    def replayer(cls: type) -> Replayer:
        plugin = DeepAgentsPlugin(model_provider=_expert_provider())
        return Replayer(workflows=[cls], plugins=[plugin])

    await replayer(ExpertLanesWorkflow).replay_workflow(history)
    with pytest.raises(NondeterminismError, match="Activity id"):
        await replayer(ReorderedExpertLanesWorkflow).replay_workflow(history)


# ---------------------------------------------------------------------------
# Lanes and names
# ---------------------------------------------------------------------------


def test_tool_call_scope_nests_and_resets() -> None:
    from temporalio.deepagents.workflow import _TOOL_CALL_PATH, tool_call_scope

    with tool_call_scope("task-a"):
        with tool_call_scope(None):
            assert _TOOL_CALL_PATH.get() == ("task-a",)
        with tool_call_scope("e1"):
            assert _TOOL_CALL_PATH.get() == ("task-a", "e1")
        assert _TOOL_CALL_PATH.get() == ("task-a",)
    assert _TOOL_CALL_PATH.get() == ()


def test_model_activity_id_names_overlapping_calls_by_lane_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from temporalio.deepagents import workflow as da_workflow

    lane = ["a"]
    monkeypatch.setattr(da_workflow, "_call_lane", lambda: lane[0])
    state = da_workflow._ModelDispatches(named=True)

    # Not overlapping: the sequence id, but the call still counts on its lane.
    assert da_workflow._model_activity_id(state, {}) is None
    state.in_flight = 1
    assert da_workflow._model_activity_id(state, {}) == "deepagents.model:a:2"
    lane[0] = "b"
    assert da_workflow._model_activity_id(state, {}) == "deepagents.model:b:1"
    # A caller-set activity_id is kept and does not count.
    assert da_workflow._model_activity_id(state, {"activity_id": "mine"}) is None
    assert da_workflow._model_activity_id(state, {}) == "deepagents.model:b:2"
    # A run recorded before the patch keeps sequence ids.
    state = da_workflow._ModelDispatches(in_flight=1, named=False)
    assert da_workflow._model_activity_id(state, {}) is None


def test_deep_lane_activity_id_is_bounded_and_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from temporalio.deepagents import workflow as da_workflow

    lane = json.dumps(["agent", *["provider-call-id-" * 8] * 4], separators=(",", ":"))
    monkeypatch.setattr(da_workflow, "_call_lane", lambda: lane)
    state = da_workflow._ModelDispatches(in_flight=1, named=True)
    expected = f"deepagents.model:{hashlib.sha256(lane.encode()).hexdigest()[:32]}:1"
    activity_id = da_workflow._model_activity_id(state, {})
    assert activity_id == expected
    assert activity_id is not None
    assert len(activity_id.encode("utf-8")) <= 200
    assert (
        da_workflow._model_activity_id(
            da_workflow._ModelDispatches(in_flight=1, named=True), {}
        )
        == expected
    )
