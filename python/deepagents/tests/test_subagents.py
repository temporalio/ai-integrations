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

import asyncio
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
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import BaseTool, StructuredTool

    from temporalio.deepagents import DeepAgentsPlugin, TemporalBackend, TemporalModel
    from temporalio.deepagents.testing import FakeModel, mock_model_provider
    from tests.helpers.deepagents_tools import (
        RegenerateToolCallIds,
        ask_expert,
        current_time,
        lookup,
        lookup_activity,
        lookup_activity_unset_id,
    )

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


class _LaneCoordinator(FakeModel):
    """Resume from the transcript even when Reset uses a fresh Worker."""

    def __init__(self, tasks: AIMessage) -> None:
        super().__init__([tasks])

    async def _agenerate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        if any(message.type == "tool" for message in messages):
            return ChatResult(
                generations=[
                    ChatGeneration(message=AIMessage(content="Both answered."))
                ]
            )
        return await super()._agenerate(messages, *args, **kwargs)


def _lanes_provider(task_text: str = "different") -> Any:
    """A model provider with one script per model name, so lanes stay apart."""
    tasks = _lanes_tasks(
        *_LANES_TASK_TEXT[task_text], _LANES_SUBAGENTS.get(task_text, ("a", "b"))
    )

    def provider(name: str) -> FakeModel:
        if name == "fake:main":
            return _LaneCoordinator(tasks)
        return FakeModel([{"fake:a": "A-answer", "fake:b": "B-answer"}[name]])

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


async def _activity_ids_and_markers(
    handle: Any, activity_type: str = INVOKE_MODEL
) -> tuple[list[str], list[str]]:
    ids, markers = [], []
    async for event in handle.fetch_history_events():
        if event.HasField("activity_task_scheduled_event_attributes"):
            attrs = event.activity_task_scheduled_event_attributes
            if attrs.activity_type.name == activity_type:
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

    ids, markers = await _activity_ids_and_markers(handle)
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
async def test_model_activity_ids_ignore_transcript_content(
    env: WorkflowEnvironment,
) -> None:
    histories = []
    named_ids = []
    for task_text in ("different", "oversized"):
        task_queue = f"da-transcript-independent-ids-{task_text}"
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[ParallelLanesWorkflow],
            plugins=[DeepAgentsPlugin(model_provider=_lanes_provider(task_text))],
        ):
            handle = await env.client.start_workflow(
                ParallelLanesWorkflow.run,
                id=f"da-transcript-independent-ids-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            assert await handle.result() == ["task-a=A-answer", "task-b=B-answer"]
            histories.append(await handle.fetch_history())
            ids, _ = await _activity_ids_and_markers(handle)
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
        history = await handle.fetch_history()

    named_schedule = next(
        event
        for event in history.events
        if event.HasField("activity_task_scheduled_event_attributes")
        and event.activity_task_scheduled_event_attributes.activity_id.startswith(
            "deepagents.model:"
        )
    )
    named_completion = next(
        event
        for event in history.events
        if event.HasField("activity_task_completed_event_attributes")
        and event.activity_task_completed_event_attributes.scheduled_event_id
        == named_schedule.event_id
    )
    # Keep the named Activity and its result in the reset run's replay prefix.
    reset_point = next(
        event.event_id
        for event in history.events
        if event.event_id > named_completion.event_id
        and event.HasField("workflow_task_completed_event_attributes")
    )
    reset = await env.client.workflow_service.reset_workflow_execution(
        ResetWorkflowExecutionRequest(
            namespace=env.client.namespace,
            workflow_execution=WorkflowExecution(workflow_id=workflow_id),
            reason="Verify replay-stable model lanes",
            workflow_task_finish_event_id=reset_point,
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
        reset_history = await reset_handle.fetch_history()

    assert reset.run_id != history.run_id
    assert reset_history.events[named_schedule.event_id - 1] == named_schedule
    assert reset_history.events[named_completion.event_id - 1] == named_completion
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
    ids, markers = await _activity_ids_and_markers(handle)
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
    """Lists files until summarization offloads its history, reads it, then answers.

    ``reader`` is ``read_file`` (reads the file by its path) or ``grep`` (a
    pathless content search whose arguments never name the file).
    """

    answer: str = ""
    reader: str = "read_file"

    def __init__(self, answer: str, reader: str) -> None:
        super().__init__(["unused"], answer=answer)
        self.reader = reader

    def _respond(self, messages: list[Any]) -> AIMessage:
        if any(
            m.type == "tool" and "Summarized at" in str(m.content) for m in messages
        ):
            return AIMessage(content=self.answer)
        paths = [p for m in messages for p in _HISTORY_FILE.findall(str(m.content))]
        tool_call_id = f"call-{uuid.uuid4().hex[:8]}"
        if paths and self.reader == "grep":
            args = {"pattern": "Summarized at", "output_mode": "content"}
            call = {"name": "grep", "args": args}
        elif paths:
            call = {"name": "read_file", "args": {"file_path": paths[0]}}
        else:
            call = {"name": "ls", "args": {"path": "/"}}
        return AIMessage(content="", tool_calls=[{**call, "id": tool_call_id}])

    def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(generations=[ChatGeneration(message=self._respond(messages))])

    async def _agenerate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        return self._generate(messages)


def _summarized_lanes_provider(reader: str) -> Any:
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
        return _ReadsSummarizedHistory(f"{name}-answer", reader)

    return provider


# ---------------------------------------------------------------------------
# Lanes whose transcripts do not replay identically, or cannot be told apart
# ---------------------------------------------------------------------------


class _ReadBackOrder(AgentMiddleware):
    """Overlaps the lanes' first model calls after they read their history back.

    Each lane holds that call until both lanes reach it. Lane ``first`` then
    makes its call, and the other lane waits for it to start, so the second
    call is dispatched while the first is in flight however fast either lane
    got there. Decided by ``reached`` (by default, whether the lane read its
    history back) from messages that replay from history.
    """

    def __init__(
        self,
        lane: str,
        first: str,
        ready: set[str],
        started: set[str],
        reached: Any = None,
    ) -> None:
        super().__init__()
        self.lane, self.first = lane, first
        self.ready, self.started = ready, started
        self.reached = reached or _read_back

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if self.reached(request.messages) and self.lane not in self.started:
            self.ready.add(self.lane)
            await workflow.wait_condition(lambda: len(self.ready) == 2)
            if self.lane != self.first:
                await workflow.wait_condition(lambda: self.first in self.started)
            self.started.add(self.lane)
        return await handler(request)


def _read_back(messages: list[Any]) -> bool:
    return any(
        call.get("name") == "grep"
        or (
            call.get("name") == "read_file"
            and "conversation_history" in str(call.get("args"))
        )
        for m in messages
        if m.type == "ai"
        for call in getattr(m, "tool_calls", None) or []
    )


async def _run_summarized_lanes(first: str) -> list[str]:
    ready: set[str] = set()
    started: set[str] = set()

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
                _ReadBackOrder(name, first, ready, started),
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
@pytest.mark.parametrize("reader", ["read_file", "grep"])
async def test_lanes_stay_named_after_reading_summarized_history(
    env: WorkflowEnvironment, reader: str
) -> None:
    """A lane that read its summarized history back still names its calls.

    What that read returns differs on replay (the middleware writes the file
    under a new name, with a new ``## Summarized at`` heading); the names do
    not depend on it, so the run replays and a later reorder is still caught.
    The ``grep`` case reads the history without naming the file.
    """
    task_queue = f"da-summarized-read-back-{reader}"
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[SummarizedLanesReadBackWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_summarized_lanes_provider(reader))],
    ):
        handle = await env.client.start_workflow(
            SummarizedLanesReadBackWorkflow.run,
            id=f"{task_queue}-{uuid.uuid4()}",
            task_queue=task_queue,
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
        plugins=[DeepAgentsPlugin(model_provider=_summarized_lanes_provider(reader))],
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


def _read_clock(messages: list[Any]) -> bool:
    return any(m.type == "tool" and m.name == "current_time" for m in messages)


@workflow.defn
class ClockLanesWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        ready: set[str] = set()
        started: set[str] = set()

        def lane(name: str) -> dict[str, Any]:
            return {
                "name": name,
                "description": f"Lane {name}.",
                "system_prompt": "Answer.",
                "model": f"fake:{name}",
                "tools": [current_time],
                "middleware": [
                    _ReadBackOrder(name, "a", ready, started, reached=_read_clock)
                ],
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
    # Lane b's call after the clock result waits for lane a's to start, so it
    # is named while carrying a time that differs on replay.
    clock_result = re.compile(rb'"tool_call_id":\s*"clock-b"')
    assert [
        e
        for e in history.events
        if e.HasField("activity_task_scheduled_event_attributes")
        and e.activity_task_scheduled_event_attributes.activity_id.startswith(
            'deepagents.model:["b","task-b"]'
        )
        and clock_result.search(
            b"".join(
                p.data
                for p in e.activity_task_scheduled_event_attributes.input.payloads
            )
        )
    ]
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
    ids, _ = await _activity_ids_and_markers(handle)
    assert 'deepagents.model:["a","task-a","e2"]:1' in ids, ids

    def replayer(cls: type) -> Replayer:
        plugin = DeepAgentsPlugin(model_provider=_expert_provider())
        return Replayer(workflows=[cls], plugins=[plugin])

    await replayer(ExpertLanesWorkflow).replay_workflow(history)
    with pytest.raises(NondeterminismError, match="Activity id"):
        await replayer(ReorderedExpertLanesWorkflow).replay_workflow(history)


# ---------------------------------------------------------------------------
# Parallel tools and backend operations
# ---------------------------------------------------------------------------


class _LookupOrder(AgentMiddleware):
    """Delay the first lookup without emitting any Workflow commands."""

    def __init__(self, reorder: bool) -> None:
        super().__init__()
        self.reorder = reorder

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if self.reorder and request.tool_call["args"].get("key") == "a":
            for _ in range(5):
                await asyncio.sleep(0)
        return await handler(request)


class _LookupBackend:
    async def aread(self, key: str) -> str:
        return lookup(key)


async def _run_parallel_lookups(
    use_backend: bool, variant: str, *, reorder: bool
) -> list[str]:
    """Run two parallel lookups.

    ``variant`` is ``"unset-id"`` to pass ``activity_id=None`` in the Activity
    options, or ``"regenerated-ids"`` to replace the model's tool call IDs
    inside the workflow.
    """
    unset_id = variant == "unset-id"
    lookup_tool: BaseTool
    if use_backend:
        backend = TemporalBackend(
            _LookupBackend(),
            activity_options={"activity_id": None} if unset_id else None,
        )

        async def lookup_through_backend(key: str) -> str:
            """Look up a value through the durable backend."""
            return str(await backend.aread(key))

        lookup_tool = StructuredTool.from_function(
            coroutine=lookup_through_backend, name="lookup"
        )
    else:
        lookup_tool = lookup_activity_unset_id if unset_id else lookup_activity

    middleware: list[AgentMiddleware] = [_LookupOrder(reorder)]
    if variant == "regenerated-ids":
        middleware.append(RegenerateToolCallIds())
    agent = create_deep_agent(
        name="lookup-agent",
        model="fake:lookup",
        tools=[lookup_tool],
        middleware=middleware,
    )
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Look up both keys."}]}
    )
    calls = {
        call["id"]: call["args"]["key"]
        for m in result["messages"]
        if m.type == "ai"
        for call in m.tool_calls
    }
    # With regenerated IDs, a replayed tool_as_activity result keeps the call
    # ID recorded in history, which the new tool calls no longer use.
    return sorted(
        f"{calls.get(m.tool_call_id, '?')}={m.content}"
        for m in result["messages"]
        if m.type == "tool"
    )


@workflow.defn(name="ParallelLookupWorkflow")
class ParallelLookupWorkflow:
    @workflow.run
    async def run(self, use_backend: bool, variant: str = "") -> list[str]:
        return await _run_parallel_lookups(use_backend, variant, reorder=False)


@workflow.defn(name="ParallelLookupWorkflow")
class ReorderedParallelLookupWorkflow:
    @workflow.run
    async def run(self, use_backend: bool, variant: str = "") -> list[str]:
        return await _run_parallel_lookups(use_backend, variant, reorder=True)


async def _parallel_lookup_history(
    env: WorkflowEnvironment, kind: str, variant: str = ""
) -> WorkflowHistory:
    calls = AIMessage(
        content="",
        tool_calls=[
            {"name": "lookup", "id": f"call-{key}", "args": {"key": key}}
            for key in ("a", "b")
        ],
    )
    # Both lookup tests record a history. A queue per run keeps a worker in
    # another test process from answering with its own scripted model.
    task_queue = f"da-parallel-{kind}-lookup-{uuid.uuid4()}"
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[ParallelLookupWorkflow],
        plugins=[
            DeepAgentsPlugin(
                model_provider=mock_model_provider([calls, "Both values found."])
            )
        ],
    ):
        handle = await env.client.start_workflow(
            ParallelLookupWorkflow.run,
            args=[kind == "backend", variant],
            id=task_queue,
            task_queue=task_queue,
        )
        assert await handle.result() == ["a=value-for-a", "b=value-for-b"]
        history = await handle.fetch_history()
    activity_type = (
        "deepagents.backend_op" if kind == "backend" else "deepagents.invoke_tool"
    )
    ids, markers = await _activity_ids_and_markers(handle, activity_type)
    sequence_id, second_id = ids
    assert sequence_id.isdecimal()
    if variant == "regenerated-ids":
        # The call IDs are not in any recorded model response, so the
        # SDK's sequence IDs stay.
        assert second_id.isdecimal()
    else:
        assert second_id == f'deepagents.{kind}:["lookup-agent","call-b"]:1'
        assert sum(_PATCH_ID in marker for marker in markers) == 1
    return history


@pytest.mark.parametrize("variant", ["", "unset-id", "regenerated-ids"])
@pytest.mark.parametrize("kind", ["tool", "backend"])
async def test_parallel_lookup_activities_replay_unchanged(
    env: WorkflowEnvironment, kind: str, variant: str
) -> None:
    history = await _parallel_lookup_history(env, kind, variant)
    await _replay(ParallelLookupWorkflow, history)


@pytest.mark.parametrize("variant", ["", "unset-id"])
@pytest.mark.parametrize("kind", ["tool", "backend"])
async def test_reordered_parallel_lookup_activities_fail_replay(
    env: WorkflowEnvironment, kind: str, variant: str
) -> None:
    history = await _parallel_lookup_history(env, kind, variant)
    with pytest.raises(NondeterminismError, match="Activity id"):
        await _replay(ReorderedParallelLookupWorkflow, history)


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


def test_activity_id_names_overlapping_calls_by_lane_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from temporalio.deepagents import workflow as da_workflow

    lane = ["a"]
    monkeypatch.setattr(da_workflow, "_call_lane", lambda *_: lane[0])
    patches: list[str] = []

    def patched(patch_id: str) -> bool:
        patches.append(patch_id)
        return True

    monkeypatch.setattr(workflow, "patched", patched)
    state = da_workflow._ActivityDispatches()

    # Not overlapping: the sequence id, but the call still counts on its lane.
    assert da_workflow._lane_activity_id(state, "model", {}, None) is None
    assert not patches
    state.in_flight["model"] = 1
    assert (
        da_workflow._lane_activity_id(state, "model", {}, None)
        == "deepagents.model:a:2"
    )
    lane[0] = "b"
    assert (
        da_workflow._lane_activity_id(state, "model", {}, None)
        == "deepagents.model:b:1"
    )
    # A caller-set activity_id is kept and does not count.
    assert (
        da_workflow._lane_activity_id(state, "model", {"activity_id": "mine"}, None)
        is None
    )
    assert (
        da_workflow._lane_activity_id(state, "model", {}, None)
        == "deepagents.model:b:2"
    )
    # The SDK leaves an empty or None activity_id unset, so the lane names it.
    assert (
        da_workflow._lane_activity_id(state, "model", {"activity_id": None}, None)
        == "deepagents.model:b:3"
    )
    assert (
        da_workflow._lane_activity_id(state, "model", {"activity_id": ""}, None)
        == "deepagents.model:b:4"
    )
    for kind in ("tool", "backend"):
        assert da_workflow._lane_activity_id(state, kind, {}, None) is None
        state.in_flight[kind] = 1
        assert (
            da_workflow._lane_activity_id(state, kind, {}, None)
            == f"deepagents.{kind}:b:2"
        )
    assert patches == [_PATCH_ID]

    # A run recorded before the patch keeps sequence ids.
    state.named = False
    for kind in ("model", "tool", "backend"):
        assert da_workflow._lane_activity_id(state, kind, {}, None) is None


def test_deep_lane_activity_id_is_bounded_and_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from temporalio.deepagents import workflow as da_workflow

    lane = json.dumps(["agent", *["provider-call-id-" * 8] * 4], separators=(",", ":"))
    monkeypatch.setattr(da_workflow, "_call_lane", lambda *_: lane)
    state = da_workflow._ActivityDispatches(named=True)
    state.in_flight["model"] = 1
    expected = f"deepagents.model:{hashlib.sha256(lane.encode()).hexdigest()[:32]}:1"
    activity_id = da_workflow._lane_activity_id(state, "model", {}, None)
    assert activity_id == expected
    assert activity_id is not None
    assert len(activity_id.encode("utf-8")) <= 200
    state.calls.clear()
    assert da_workflow._lane_activity_id(state, "model", {}, None) == expected


def test_lane_needs_tool_call_ids_from_recorded_model_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from temporalio.deepagents import _serde
    from temporalio.deepagents import workflow as da_workflow

    state = da_workflow._ActivityDispatches()
    monkeypatch.setattr(da_workflow, "_run_dispatches", lambda: state)
    da_workflow._record_tool_call_ids(
        _serde.dump_object(
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "id": "task-a", "args": {}}],
                invalid_tool_calls=[
                    {"name": "x", "id": "bad-1", "args": "{", "error": None}
                ],
            )
        )
    )
    assert state.recorded_call_ids == {"task-a", "bad-1"}
    assert da_workflow._call_lane(state, None) == '[""]'
    with da_workflow.tool_call_scope("task-a"):
        assert da_workflow._call_lane(state, None) == '["","task-a"]'
        assert da_workflow._call_lane(state, "bad-1") == '["","task-a","bad-1"]'
        # Generated in the workflow, so it may differ on replay.
        assert da_workflow._call_lane(state, "generated") is None
    with da_workflow.tool_call_scope("generated"):
        assert da_workflow._call_lane(state, None) is None
    state.in_flight["tool"] = 1
    state.named = True
    assert da_workflow._lane_activity_id(state, "tool", {}, "generated") is None
    assert not state.calls


async def _run_direct_named_calls(reorder: bool) -> list[str]:
    """Two parallel direct model calls that name their agent in their config."""

    async def ask(agent: str, delay: int) -> str:
        for _ in range(delay):
            await asyncio.sleep(0)
        reply = await TemporalModel(model="fake:direct").ainvoke(
            [HumanMessage(f"Question for {agent}.")],
            config={"metadata": {"lc_agent_name": agent}},
        )
        return str(reply.content)

    return list(await asyncio.gather(ask("a", 5 if reorder else 0), ask("b", 0)))


@workflow.defn(name="DirectNamedCallsWorkflow")
class DirectNamedCallsWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_direct_named_calls(reorder=False)


@workflow.defn(name="DirectNamedCallsWorkflow")
class ReorderedDirectNamedCallsWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return await _run_direct_named_calls(reorder=True)


@pytest.mark.asyncio
async def test_direct_model_calls_use_the_agent_name_in_their_config(
    env: WorkflowEnvironment,
) -> None:
    task_queue = f"da-direct-named-calls-{uuid.uuid4()}"

    def provider(_name: str) -> FakeModel:
        return FakeModel(["answer"])

    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[DirectNamedCallsWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=provider)],
    ):
        handle = await env.client.start_workflow(
            DirectNamedCallsWorkflow.run, id=task_queue, task_queue=task_queue
        )
        assert await handle.result() == ["answer", "answer"]
        history = await handle.fetch_history()
    ids, _ = await _activity_ids_and_markers(handle)
    assert ids[0].isdecimal()
    assert ids[1] == 'deepagents.model:["b"]:1'

    def replayer(cls: type) -> Replayer:
        return Replayer(
            workflows=[cls], plugins=[DeepAgentsPlugin(model_provider=provider)]
        )

    await replayer(DirectNamedCallsWorkflow).replay_workflow(history)
    with pytest.raises(NondeterminismError, match="Activity id"):
        await replayer(ReorderedDirectNamedCallsWorkflow).replay_workflow(history)


def test_tool_call_scope_patch_lasts_until_the_last_plugin_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from temporalio.deepagents import _tools
    from temporalio.deepagents.workflow import _TOOL_CALL_PATH

    paths: list[tuple[str, ...]] = []

    def record(key: str) -> str:
        """Record the tool call path this tool runs under."""
        paths.append(_TOOL_CALL_PATH.get())
        return key

    async def arecord(key: str) -> str:
        """Record the tool call path this tool runs under."""
        return record(key)

    probe = StructuredTool.from_function(func=record, coroutine=arecord, name="probe")
    call = {"name": "probe", "args": {"key": "k"}, "id": "call-1", "type": "tool_call"}
    monkeypatch.setattr(workflow, "in_workflow", lambda: True)
    original = BaseTool.run
    _tools.install_tool_call_scope_patch()  # a Worker
    _tools.install_tool_call_scope_patch()  # a Replayer in the same process
    try:
        _tools.uninstall_tool_call_scope_patch()  # the Replayer exits
        assert BaseTool.run is not original
        probe.invoke(call)
        asyncio.run(probe.ainvoke(call))
        assert paths == [("call-1",), ("call-1",)]
    finally:
        _tools.uninstall_tool_call_scope_patch()
    assert BaseTool.run is original
