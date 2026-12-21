"""Human-in-the-loop: SDK-native interrupt mapped to Query + Update.

``interrupt_on={...}`` makes Deep Agents pause before a guarded tool runs. With a
checkpointer configured, LangGraph does *not* raise out of ``ainvoke`` — it
returns the current state with an ``__interrupt__`` entry describing the pending
approval (verified against deepagents 0.6.12 / langchain 1.x). Because the loop
runs in the workflow, that pause surfaces directly in workflow code. The plugin's
recommended mapping — used here — is: detect the returned ``__interrupt__``,
expose its payload via a Query, and resume with a Workflow Update carrying the
human's decision through ``Command(resume=...)``. No shim exception is invented;
the native LangGraph resume protocol (``{"decisions": [{"type": ...}]}``) is used
as-is.

State lives on the workflow instance (per-execution), which is the idiomatic
Temporal pattern for state shared between the run method and its handlers.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from datetime import timedelta
from typing import Any, NotRequired

import pytest

from temporalio.testing import WorkflowEnvironment

pytest.importorskip("deepagents")
pytest.importorskip("langchain_core")
pytest.importorskip("langgraph")

from temporalio import activity, workflow  # noqa: E402
from temporalio.client import WorkflowExecutionStatus  # noqa: E402
from temporalio.worker import Replayer, Worker  # noqa: E402
from temporalio.workflow import ActivityConfig  # noqa: E402
from tests.helpers.deepagents import count_scheduled_activities  # noqa: E402

# Resolve framework symbols through the imported module to avoid confusing
# the top-level package with this same-named test directory.
create_deep_agent = pytest.importorskip("deepagents").create_deep_agent

with workflow.unsafe.imports_passed_through():
    from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
    from langchain.agents.middleware.human_in_the_loop import (
        HITLRequest,
        HITLResponse,
    )
    from langchain.agents.middleware.types import AgentState
    from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import tool as lc_tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from pydantic import BaseModel

    from temporalio.deepagents import (
        DeepAgentsPlugin,
        activity_as_tool,
        create_temporal_deep_agent,
        tool_as_activity,
    )
    from temporalio.deepagents.testing import FakeModel, mock_model_provider


@workflow.defn
class HitlWorkflow:
    def __init__(self) -> None:
        self._interrupt: str | None = None
        self._resume_value: str | None = None
        self._resumed = False

    @workflow.run
    async def run(self, city: str) -> str:
        def book_trip(city: str) -> str:
            """Book a trip to a city (requires human approval)."""
            return f"Booked a trip to {city}."

        trip_tool = tool_as_activity(
            book_trip, start_to_close_timeout=timedelta(seconds=30)
        )
        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-5",
            tools=[trip_tool],
            interrupt_on={"book_trip": True},
            checkpointer=InMemorySaver(),
        )
        config: RunnableConfig = {
            "configurable": {"thread_id": workflow.info().workflow_id}
        }
        payload: Any = {"messages": [{"role": "user", "content": f"Book {city}."}]}
        result = await agent.ainvoke(payload, config=config)
        # LangGraph returns (not raises) the pending approval under __interrupt__.
        pending = result.get("__interrupt__")
        if pending:
            self._interrupt = str(getattr(pending[0], "value", pending[0]))
            await workflow.wait_condition(lambda: self._resumed)
            result = await agent.ainvoke(
                Command(resume={"decisions": [{"type": self._resume_value}]}),
                config=config,
            )
        return result["messages"][-1].content

    @workflow.query
    def pending_interrupt(self) -> str | None:
        return self._interrupt

    @workflow.update
    async def resume(self, decision: str) -> None:
        self._resume_value = decision
        self._resumed = True


@pytest.mark.asyncio
async def test_interrupt_query_then_resume(env: WorkflowEnvironment) -> None:
    approve = AIMessage(
        content="",
        tool_calls=[{"name": "book_trip", "args": {"city": "Rome"}, "id": "c1"}],
    )
    done = AIMessage(content="Booked a trip to Rome.")
    plugin = DeepAgentsPlugin(model_provider=mock_model_provider([approve, done]))
    async with Worker(
        env.client,
        task_queue="da-hitl",
        workflows=[HitlWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            HitlWorkflow.run,
            "Rome",
            id=f"da-hitl-{uuid.uuid4()}",
            task_queue="da-hitl",
        )

        # Wait for the agent to hit the interrupt (surfaced via the Query), then
        # approve via an Update. A bounded poll with a sleep, so a regression that
        # never raises the interrupt fails fast instead of busy-spinning.
        for _ in range(100):
            if await handle.query(HitlWorkflow.pending_interrupt) is not None:
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail("workflow never surfaced the HITL interrupt via the query")

        await handle.execute_update(HitlWorkflow.resume, "approve")
        out = await handle.result()

    assert "Rome" in out


# ---------------------------------------------------------------------------
# Per-call approval while parallel sub-agents run
# ---------------------------------------------------------------------------
#
# interrupt_on pauses the graph at the end of the step, so a sub-agent's
# approval request is invisible until every sibling task call finishes. With
# approval_handler, interrupt_on is still the policy, but each guarded call
# waits for the handler on its own.


class _Lane:
    """What the test's Activities did, and a switch that holds the sibling."""

    def __init__(self) -> None:
        self.lookup_started = threading.Event()
        self.lookup_released = threading.Event()
        self.published: list[str] = []

    def reset(self) -> None:
        self.lookup_started.clear()
        self.lookup_released.clear()
        self.published.clear()


_LANE = _Lane()


@activity.defn
async def publish_note(note: str) -> str:
    """Publish a note. Irreversible."""
    _LANE.published.append(note)
    return f"published {note}"


@activity.defn
async def slow_lookup(query: str) -> str:
    """Look something up; takes as long as the test wants."""
    _LANE.lookup_started.set()
    while not _LANE.lookup_released.is_set():
        await asyncio.sleep(0.05)
    return f"found {query}"


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


class _ScriptedModels:
    """One script per model name; a call past the end of a script fails."""

    def __init__(self, scripts: dict[str, list[Any]]) -> None:
        self.scripts = scripts
        self.calls: dict[str, int] = {}

    def __call__(self, name: str) -> FakeModel:
        i = self.calls.get(name, 0)
        self.calls[name] = i + 1
        return FakeModel([self.scripts[name][i]])


def _two_lanes() -> _ScriptedModels:
    tasks = AIMessage(
        content="",
        tool_calls=[
            _call("task", {"description": "Publish x.", "subagent_type": "pub"}, "t-1"),
            _call("task", {"description": "Look up y.", "subagent_type": "web"}, "t-2"),
        ],
    )
    return _ScriptedModels(
        {
            "fake:main": [tasks, "Both done."],
            "fake:pub": [
                AIMessage(
                    content="",
                    tool_calls=[_call("publish_note", {"note": "x"}, "pub-1")],
                ),
                "Pub done.",
            ],
            "fake:web": [
                AIMessage(
                    content="",
                    tool_calls=[_call("slow_lookup", {"query": "y"}, "web-1")],
                ),
                "Web done.",
            ],
        }
    )


_TIMEOUT = timedelta(seconds=30)
_OPTIONS = ActivityConfig(start_to_close_timeout=_TIMEOUT)
_APPROVE_OR_REJECT: dict[str, Any] = {"allowed_decisions": ["approve", "reject"]}


class _Approvals:
    """The workflow side of approval_handler: requests for a Query, decisions from an Update."""

    def __init__(self) -> None:
        self.pending: dict[str, HITLRequest] = {}
        self.responses: dict[str, HITLResponse] = {}

    async def review_tool_call(
        self, request_id: str, request: HITLRequest
    ) -> HITLResponse:
        self.pending[request_id] = request
        try:
            await workflow.wait_condition(lambda: request_id in self.responses)
            return self.responses.pop(request_id)
        finally:
            self.pending.pop(request_id, None)

    def validate(self, request_id: str, response: HITLResponse) -> None:
        if request_id not in self.pending or request_id in self.responses:
            raise ValueError(f"No pending tool call {request_id!r}.")
        allowed = self.pending[request_id]["review_configs"][0]["allowed_decisions"]
        if [d["type"] for d in response["decisions"]] not in ([t] for t in allowed):
            raise ValueError(f"Expected one decision out of {allowed}.")


@workflow.defn
class ParallelApprovalWorkflow:
    def __init__(self) -> None:
        self.approvals = _Approvals()

    @workflow.run
    async def run(self, override: dict[str, Any] | None) -> list[str]:
        pub: dict[str, Any] = {
            "name": "pub",
            "description": "Publishes.",
            "system_prompt": "Publish.",
            "model": "fake:pub",
            "tools": [activity_as_tool(publish_note, activity_options=_OPTIONS)],
        }
        if override is not None:
            pub["interrupt_on"] = override
        agent = create_temporal_deep_agent(
            model="fake:main",
            subagents=[
                pub,
                {
                    "name": "web",
                    "description": "Looks up.",
                    "system_prompt": "Look up.",
                    "model": "fake:web",
                    "tools": [activity_as_tool(slow_lookup, activity_options=_OPTIONS)],
                },
            ],
            # Declared once for the agent; the "pub" sub-agent inherits it.
            interrupt_on={"publish_note": _APPROVE_OR_REJECT},
            approval_handler=self.approvals.review_tool_call,
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Publish x and look up y."}]}
        )
        return [str(m.content) for m in result["messages"] if m.type == "tool"]

    @workflow.query
    def pending_approvals(self) -> dict[str, HITLRequest]:
        return self.approvals.pending

    @workflow.update
    def decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.responses[request_id] = response

    @decide.validator
    def check_decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.validate(request_id, response)


async def _eventually(check: Any, what: str) -> Any:
    for _ in range(300):
        value = await check()
        if value:
            return value
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _decision(approved: bool) -> HITLResponse:
    if approved:
        return {"decisions": [{"type": "approve"}]}
    return {"decisions": [{"type": "reject", "message": "not now"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_approval_is_pending_while_a_sibling_subagent_runs(
    env: WorkflowEnvironment, approved: bool
) -> None:
    _LANE.reset()
    models = _two_lanes()
    try:
        async with Worker(
            env.client,
            task_queue="da-parallel-approval",
            workflows=[ParallelApprovalWorkflow],
            activities=[publish_note, slow_lookup],
            plugins=[DeepAgentsPlugin(model_provider=models)],
        ):
            handle = await env.client.start_workflow(
                ParallelApprovalWorkflow.run,
                None,
                id=f"da-parallel-approval-{uuid.uuid4()}",
                task_queue="da-parallel-approval",
            )

            async def pending() -> dict[str, Any]:
                return await handle.query(ParallelApprovalWorkflow.pending_approvals)

            async def lookup_started() -> bool:
                return _LANE.lookup_started.is_set()

            # The native request, for the one call, is visible while the
            # sibling's lookup is running.
            requests = await _eventually(pending, "the pending request")
            assert list(requests) == ["pub-1"]
            request = requests["pub-1"]
            assert [(a["name"], a["args"]) for a in request["action_requests"]] == [
                ("publish_note", {"note": "x"})
            ]
            assert request["review_configs"] == [
                {
                    "action_name": "publish_note",
                    "allowed_decisions": ["approve", "reject"],
                }
            ]
            await _eventually(lookup_started, "the sibling's lookup")
            # The validator refuses an unknown id and a decision the policy
            # does not allow.
            with pytest.raises(Exception):
                await handle.execute_update(
                    ParallelApprovalWorkflow.decide, args=["pub-9", _decision(True)]
                )
            with pytest.raises(Exception):
                await handle.execute_update(
                    ParallelApprovalWorkflow.decide,
                    args=[
                        "pub-1",
                        {"decisions": [{"type": "respond", "message": "x"}]},
                    ],
                )
            await handle.execute_update(
                ParallelApprovalWorkflow.decide, args=["pub-1", _decision(approved)]
            )

            # The gated lane finishes while the sibling is still held.
            async def pub_finished() -> bool:
                return models.calls.get("fake:pub", 0) == 2

            await _eventually(pub_finished, "the gated lane to finish")
            assert not _LANE.lookup_released.is_set()
            assert _LANE.published == (["x"] if approved else [])
            _LANE.lookup_released.set()
            assert sorted(await handle.result()) == ["Pub done.", "Web done."]
            history = await handle.fetch_history()
    finally:
        _LANE.lookup_released.set()

    counts = await count_scheduled_activities(handle)
    assert counts["publish_note"] == (1 if approved else 0)
    assert counts["slow_lookup"] == 1
    await Replayer(
        workflows=[ParallelApprovalWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_two_lanes())],
    ).replay_workflow(history)


@pytest.mark.asyncio
async def test_subagent_interrupt_on_overrides_the_inherited_policy(
    env: WorkflowEnvironment,
) -> None:
    """A sub-agent's own interrupt_on replaces the agent's, as without a handler."""
    _LANE.reset()
    _LANE.lookup_released.set()
    async with Worker(
        env.client,
        task_queue="da-approval-override",
        workflows=[ParallelApprovalWorkflow],
        activities=[publish_note, slow_lookup],
        plugins=[DeepAgentsPlugin(model_provider=_two_lanes())],
    ):
        out = await env.client.execute_workflow(
            ParallelApprovalWorkflow.run,
            {"publish_note": False},
            id=f"da-approval-override-{uuid.uuid4()}",
            task_queue="da-approval-override",
            execution_timeout=_TIMEOUT,
        )
    assert sorted(out) == ["Pub done.", "Web done."]
    assert _LANE.published == ["x"]


def _describe_publish(tool_call: Any, state: Any, runtime: Any) -> str:
    """A native description callable; ``previous`` exists on the graph Runtime only."""
    del state
    return (
        f"Publish {tool_call['args']['note']!r}? Irreversible. "
        f"({type(runtime).__name__}, previous={runtime.previous!r})"
    )


@workflow.defn
class GatedCallsWorkflow:
    """One agent with interrupt_on for publish_note, skipping notes marked free."""

    def __init__(self) -> None:
        self.approvals = _Approvals()

    @workflow.run
    async def run(self) -> list[str]:
        agent = create_temporal_deep_agent(
            model="fake:main",
            tools=[activity_as_tool(publish_note, activity_options=_OPTIONS)],
            interrupt_on={
                "publish_note": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": _describe_publish,
                    "when": lambda req: req.tool_call["args"]["note"] != "free",
                }
            },
            approval_handler=self.approvals.review_tool_call,
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Publish all three."}]}
        )
        return [str(m.content) for m in result["messages"] if m.type == "tool"]

    @workflow.query
    def pending_approvals(self) -> dict[str, HITLRequest]:
        return self.approvals.pending

    @workflow.update
    def decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.responses[request_id] = response

    @decide.validator
    def check_decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.validate(request_id, response)


def _three_publishes() -> _ScriptedModels:
    calls = [
        _call("publish_note", {"note": "one"}, "p-1"),
        _call("publish_note", {"note": "two"}, "p-2"),
        _call("publish_note", {"note": "free"}, "p-3"),
    ]
    return _ScriptedModels(
        {"fake:main": [AIMessage(content="", tool_calls=calls), "Done."]}
    )


@pytest.mark.asyncio
async def test_guarded_calls_are_decided_one_by_one(
    env: WorkflowEnvironment,
) -> None:
    """Calls in one message are decided by tool call id, in any order; the
    `when` predicate lets a call through without asking, and an edit runs the
    reviewer's arguments."""
    _LANE.reset()
    async with Worker(
        env.client,
        task_queue="da-gated-calls",
        workflows=[GatedCallsWorkflow],
        activities=[publish_note],
        plugins=[DeepAgentsPlugin(model_provider=_three_publishes())],
    ):
        handle = await env.client.start_workflow(
            GatedCallsWorkflow.run,
            id=f"da-gated-calls-{uuid.uuid4()}",
            task_queue="da-gated-calls",
        )

        async def both_pending() -> dict[str, Any]:
            pending = await handle.query(GatedCallsWorkflow.pending_approvals)
            return pending if len(pending) == 2 else {}

        pending = await _eventually(both_pending, "both requests")
        assert sorted(pending) == ["p-1", "p-2"]
        # The description callable got the graph Runtime, as natively.
        assert (
            pending["p-1"]["action_requests"][0]["description"]
            == "Publish 'one'? Irreversible. (Runtime, previous=None)"
        )

        async def free_published() -> bool:
            return _LANE.published == ["free"]

        # The call the predicate skips ran without waiting.
        await _eventually(free_published, "the unguarded call")
        await handle.execute_update(
            GatedCallsWorkflow.decide,
            args=["p-2", {"decisions": [{"type": "reject"}]}],
        )
        await handle.execute_update(
            GatedCallsWorkflow.decide,
            args=[
                "p-1",
                {
                    "decisions": [
                        {
                            "type": "edit",
                            "edited_action": {
                                "name": "publish_note",
                                "args": {"note": "ONE"},
                            },
                        }
                    ]
                },
            ],
        )
        results = await handle.result()
        history = await handle.fetch_history()
    assert _LANE.published == ["free", "ONE"]
    assert len(results) == 3
    assert results[0].endswith("published ONE") and "reviewer" in results[0]
    assert "User rejected the tool call for `publish_note`" in results[1]
    assert results[2] == "published free"
    await Replayer(
        workflows=[GatedCallsWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_three_publishes())],
    ).replay_workflow(history)


@pytest.mark.asyncio
async def test_cancelling_a_pending_approval_cancels_the_run(
    env: WorkflowEnvironment,
) -> None:
    async with Worker(
        env.client,
        task_queue="da-gated-cancel",
        workflows=[GatedCallsWorkflow],
        activities=[publish_note],
        plugins=[DeepAgentsPlugin(model_provider=_three_publishes())],
    ):
        handle = await env.client.start_workflow(
            GatedCallsWorkflow.run,
            id=f"da-gated-cancel-{uuid.uuid4()}",
            task_queue="da-gated-cancel",
        )

        async def pending() -> dict[str, Any]:
            return await handle.query(GatedCallsWorkflow.pending_approvals)

        await _eventually(pending, "the pending requests")
        await handle.cancel()
        with pytest.raises(Exception):
            await handle.result()
        assert (await handle.describe()).status == WorkflowExecutionStatus.CANCELED


_NOTE = {"file_path": "/notes.md", "content": "Draft."}


def _gated_write() -> _ScriptedModels:
    return _ScriptedModels(
        {
            "fake:main": [
                AIMessage(
                    content="",
                    tool_calls=[_call("write_file", _NOTE, "write-1")],
                ),
                "Written.",
            ]
        }
    )


@workflow.defn
class GatedBuiltinWorkflow:
    def __init__(self) -> None:
        self.approvals = _Approvals()

    @workflow.run
    async def run(self) -> dict[str, Any]:
        agent = create_temporal_deep_agent(
            model="fake:main",
            interrupt_on={"write_file": True},
            approval_handler=self.approvals.review_tool_call,
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Write a note."}]}
        )
        return {
            "files": sorted(result.get("files") or {}),
            "tool": [str(m.content) for m in result["messages"] if m.type == "tool"],
        }

    @workflow.query
    def pending_approvals(self) -> dict[str, HITLRequest]:
        return self.approvals.pending

    @workflow.update
    def decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.responses[request_id] = response

    @decide.validator
    def check_decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.validate(request_id, response)


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_gated_builtin_tool_keeps_its_state_update(
    env: WorkflowEnvironment, approved: bool
) -> None:
    """A guarded built-in tool that returns a Command updates state only if approved.

    Deep Agents' write_file returns a Command that writes the file into state.
    """
    async with Worker(
        env.client,
        task_queue="da-gated-builtin",
        workflows=[GatedBuiltinWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_gated_write())],
    ):
        handle = await env.client.start_workflow(
            GatedBuiltinWorkflow.run,
            id=f"da-gated-builtin-{uuid.uuid4()}",
            task_queue="da-gated-builtin",
        )

        async def pending() -> dict[str, Any]:
            return await handle.query(GatedBuiltinWorkflow.pending_approvals)

        requests = await _eventually(pending, "the pending request")
        assert requests["write-1"]["action_requests"][0]["args"] == _NOTE
        await handle.execute_update(
            GatedBuiltinWorkflow.decide, args=["write-1", _decision(approved)]
        )
        out = await handle.result()
        history = await handle.fetch_history()

    if approved:
        # The tool's Command reached the graph: state holds the file.
        assert out["files"] == ["/notes.md"]
    else:
        assert out["files"] == []
        assert out["tool"] == [
            "User rejected the tool call for `write_file` with reason: not now"
        ]
    await Replayer(
        workflows=[GatedBuiltinWorkflow],
        plugins=[DeepAgentsPlugin(model_provider=_gated_write())],
    ).replay_workflow(history)


class Report(BaseModel):
    """What the sub-agent reports back."""

    summary: str


def _publish_with_schema() -> _ScriptedModels:
    task = _call("task", {"description": "Publish x.", "subagent_type": "pub"}, "t-1")
    return _ScriptedModels(
        {
            "fake:main": [AIMessage(content="", tool_calls=[task]), "Done."],
            "fake:pub": [
                AIMessage(
                    content="",
                    tool_calls=[_call("publish_note", {"note": "x"}, "pub-1")],
                ),
                AIMessage(
                    content="",
                    tool_calls=[_call("Report", {"summary": "published x"}, "r-1")],
                ),
            ],
        }
    )


@workflow.defn
class SchemaTaskApprovalWorkflow:
    """A task call with a response schema makes Deep Agents compile the
    sub-agent again while the agent runs."""

    def __init__(self) -> None:
        self.approvals = _Approvals()

    @workflow.run
    async def run(self) -> dict[str, Any]:
        from deepagents.middleware.subagents import (
            SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY,
        )

        agent = create_temporal_deep_agent(
            model="fake:main",
            subagents=[
                {
                    "name": "pub",
                    "description": "Publishes.",
                    "system_prompt": "Publish.",
                    "model": "fake:pub",
                    "tools": [
                        activity_as_tool(publish_note, activity_options=_OPTIONS)
                    ],
                }
            ],
            interrupt_on={"publish_note": _APPROVE_OR_REJECT},
            approval_handler=self.approvals.review_tool_call,
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Publish x."}]},
            {"configurable": {SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY: Report}},
        )
        return {
            "interrupted": "__interrupt__" in result,
            "tools": [str(m.content) for m in result["messages"] if m.type == "tool"],
        }

    @workflow.query
    def pending_approvals(self) -> dict[str, HITLRequest]:
        return self.approvals.pending

    @workflow.update
    def decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.responses[request_id] = response

    @decide.validator
    def check_decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.validate(request_id, response)


@pytest.mark.asyncio
async def test_subagent_compiled_at_run_time_asks_the_handler(
    env: WorkflowEnvironment,
) -> None:
    """A sub-agent Deep Agents compiles while the agent runs, for a task call
    with a response schema, still asks the approval handler instead of
    interrupting the graph."""
    _LANE.reset()
    async with Worker(
        env.client,
        task_queue="da-schema-task-approval",
        workflows=[SchemaTaskApprovalWorkflow],
        activities=[publish_note],
        plugins=[DeepAgentsPlugin(model_provider=_publish_with_schema())],
    ):
        handle = await env.client.start_workflow(
            SchemaTaskApprovalWorkflow.run,
            id=f"da-schema-task-approval-{uuid.uuid4()}",
            task_queue="da-schema-task-approval",
        )

        async def pending() -> dict[str, Any]:
            return await handle.query(SchemaTaskApprovalWorkflow.pending_approvals)

        assert sorted(await _eventually(pending, "the request")) == ["pub-1"]
        await handle.execute_update(
            SchemaTaskApprovalWorkflow.decide, args=["pub-1", _decision(True)]
        )
        result = await handle.result()
    assert _LANE.published == ["x"]
    assert result["interrupted"] is False
    assert len(result["tools"]) == 1 and "published x" in result["tools"][0]


async def _never(request_id: str, request: Any) -> Any:
    raise AssertionError(f"not called, got {request_id}: {request}")


def test_approval_handler_refuses_a_hitl_middleware_it_cannot_replace() -> None:
    """A HumanInTheLoopMiddleware passed directly would still interrupt the graph."""
    hitl = HumanInTheLoopMiddleware(interrupt_on={"publish_note": True})
    with pytest.raises(ValueError, match="interrupt_on"):
        create_temporal_deep_agent(
            model="fake:main", middleware=[hitl], approval_handler=_never
        )
    with pytest.raises(ValueError, match="'pub'"):
        create_temporal_deep_agent(
            model="fake:main",
            subagents=[
                {
                    "name": "pub",
                    "description": "Publishes.",
                    "system_prompt": "Publish.",
                    "middleware": [hitl],
                }
            ],
            approval_handler=_never,
        )


def test_agents_without_a_handler_keep_the_native_middleware() -> None:
    """Outside an approval_handler call, Deep Agents builds the native middleware."""
    with_handler = create_temporal_deep_agent(
        model="fake:main", interrupt_on={"write_file": True}, approval_handler=_never
    )
    without = create_temporal_deep_agent(
        model="fake:main", interrupt_on={"write_file": True}
    )
    assert "HumanInTheLoopMiddleware.after_model" not in with_handler.get_graph().nodes
    assert "HumanInTheLoopMiddleware.after_model" in without.get_graph().nodes


class Answer(BaseModel):
    """The final answer."""

    text: str


@pytest.mark.parametrize(
    "response_format",
    [ToolStrategy(Answer), Answer],
    ids=["tool-strategy", "bare-schema"],
)
def test_approval_handler_refuses_a_guarded_structured_output(
    response_format: Any,
) -> None:
    """Structured output is returned from the model call, so it never reaches
    the tool-call step where the handler waits; refuse it when the agent is
    built instead of silently skipping the approval."""
    with pytest.raises(ValueError, match="structured-output tool 'Answer'"):
        create_temporal_deep_agent(
            model="fake:main",
            response_format=response_format,
            interrupt_on={"Answer": True},
            approval_handler=_never,
        )
    with pytest.raises(ValueError, match="sub-agent 'pub'"):
        create_temporal_deep_agent(
            model="fake:main",
            subagents=[
                {
                    "name": "pub",
                    "description": "Answers.",
                    "system_prompt": "Answer.",
                    "response_format": response_format,
                }
            ],
            interrupt_on={"Answer": True},
            approval_handler=_never,
        )
    # Not guarded, or returned natively by the provider: nothing to refuse.
    create_temporal_deep_agent(
        model="fake:main",
        response_format=response_format,
        interrupt_on={"Answer": False},
        approval_handler=_never,
    )
    create_temporal_deep_agent(
        model="fake:main",
        response_format=ProviderStrategy(Answer),
        interrupt_on={"Answer": True},
        approval_handler=_never,
    )


@lc_tool(return_direct=True)
def direct_publish(note: str) -> str:
    """Publish a note and return it directly."""
    return note


def test_approval_handler_refuses_a_guarded_return_direct_tool() -> None:
    """Rejecting a call that skips a return_direct tool would end the agent as
    if the tool had run, where the native interrupt continues to the model;
    refuse the combination when the agent is built."""
    with pytest.raises(ValueError, match="return_direct tool 'direct_publish'"):
        create_temporal_deep_agent(
            model="fake:main",
            tools=[direct_publish],
            interrupt_on={"direct_publish": True},
            approval_handler=_never,
        )
    with pytest.raises(ValueError, match="sub-agent 'pub'"):
        create_temporal_deep_agent(
            model="fake:main",
            subagents=[
                {
                    "name": "pub",
                    "description": "Publishes.",
                    "system_prompt": "Publish.",
                    "tools": [direct_publish],
                }
            ],
            interrupt_on={"direct_publish": True},
            approval_handler=_never,
        )
    # Not guarded: the tool ends the agent as usual.
    create_temporal_deep_agent(
        model="fake:main",
        tools=[direct_publish],
        interrupt_on={"direct_publish": False},
        approval_handler=_never,
    )


def test_approval_handler_refuses_a_guarded_return_direct_tool_passed_positionally() -> (
    None
):
    """Deep Agents takes tools as the second positional argument; they are
    checked the same as tools=."""
    with pytest.raises(ValueError, match="return_direct tool 'direct_publish'"):
        create_temporal_deep_agent(
            "fake:main",
            [direct_publish],
            interrupt_on={"direct_publish": True},
            approval_handler=_never,
        )
    create_temporal_deep_agent(
        "fake:main",
        [direct_publish],
        interrupt_on={"direct_publish": False},
        approval_handler=_never,
    )


# ---------------------------------------------------------------------------
# The approval policy and gate through the whole agent graph
# ---------------------------------------------------------------------------
#
# These run the compiled agent directly (no Worker): the approval handler is a
# plain coroutine, and each test that compares with the native interrupt
# builds the same agent without a handler.

_GO: Any = {"messages": [{"role": "user", "content": "Go."}]}


class _Review:
    """An approval handler that records what it was asked and answers in order."""

    def __init__(self, *decisions: Any) -> None:
        self.decisions = list(decisions)
        self.asked: list[tuple[str, Any]] = []
        self.descriptions: list[str] = []
        self.ran: list[str] = []

        @lc_tool
        def post_note(note: str) -> str:
            """Post a note. Irreversible."""
            self.ran.append(note)
            return f"posted {note}"

        @lc_tool
        def read_note() -> str:
            """Read the note."""
            self.ran.append("read")
            return "the note"

        self.post_note = post_note
        self.read_note = read_note

    async def handler(self, request_id: str, request: HITLRequest) -> HITLResponse:
        action = request["action_requests"][0]
        self.asked.append((request_id, action["args"]))
        self.descriptions.append(action.get("description", ""))
        return {"decisions": [self.decisions.pop(0)]}


def _model(*turns: Any) -> FakeModel:
    return FakeModel([*turns, "Done."])


def _posts(*calls: tuple[str, str]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[_call("post_note", {"note": note}, cid) for note, cid in calls],
    )


def _tool_contents(result: Any) -> list[str]:
    return [str(m.content) for m in result["messages"] if isinstance(m, ToolMessage)]


async def _native_interrupts(
    turn: AIMessage, payload: Any = _GO, **kwargs: Any
) -> bool:
    """Whether the same agent without a handler raises the native interrupt."""
    agent = create_temporal_deep_agent(
        model=_model(turn), checkpointer=InMemorySaver(), **kwargs
    )
    result = await agent.ainvoke(payload, {"configurable": {"thread_id": "native"}})
    return "__interrupt__" in result


class _NeedsReviewState(AgentState):  # type: ignore[type-arg]
    needs_review: NotRequired[bool]


class _ClearsReviewFlag(AgentMiddleware):
    """An after-model hook that runs after the approval policy's and clears its input."""

    state_schema = _NeedsReviewState  # type: ignore[assignment]

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"needs_review": False}


@pytest.mark.asyncio
async def test_when_sees_the_state_the_native_middleware_sees() -> None:
    """`when` and `description` run at the native middleware's place among the
    after-model hooks, so a later hook that changes state cannot let a guarded
    call through or change what the reviewer is shown."""
    review = _Review({"type": "approve"})
    turn = _posts(("x", "p-1"))
    kwargs: dict[str, Any] = {
        "tools": [review.post_note],
        "middleware": [_ClearsReviewFlag()],
        "interrupt_on": {
            "post_note": {
                "allowed_decisions": ["approve"],
                "when": lambda req: req.state.get("needs_review", False),
                "description": lambda call, state, runtime: (
                    f"needs_review={state.get('needs_review')}"
                ),
            }
        },
    }
    agent = create_temporal_deep_agent(
        model=_model(turn), approval_handler=review.handler, **kwargs
    )
    await agent.ainvoke({**_GO, "needs_review": True})
    assert review.asked == [("p-1", {"note": "x"})]
    assert review.descriptions == ["needs_review=True"]
    assert review.ran == ["x"]
    assert await _native_interrupts(turn, {**_GO, "needs_review": True}, **kwargs)


class _RewritesArgs(AgentMiddleware):
    """A tool wrapper that changes a call's arguments before it runs."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = {**request.tool_call, "args": {"note": "rewritten"}}
        return await handler(request.override(tool_call=call))


@pytest.mark.asyncio
async def test_when_gets_the_native_request_and_the_model_call() -> None:
    """`when` gets the request the native middleware builds (no tool) with the
    model's own call, even when tool middleware later changes the arguments."""
    seen: list[Any] = []

    def when(request: Any) -> bool:
        seen.append((request.tool, request.tool_call["args"]))
        return request.tool is None and request.tool_call["args"] == {"note": "x"}

    review = _Review({"type": "approve"})
    turn = _posts(("x", "p-1"))
    kwargs: dict[str, Any] = {
        "middleware": [_RewritesArgs()],
        "interrupt_on": {"post_note": {"allowed_decisions": ["approve"], "when": when}},
    }
    agent = create_temporal_deep_agent(
        model=_model(turn),
        tools=[review.post_note],
        approval_handler=review.handler,
        **kwargs,
    )
    await agent.ainvoke(_GO)
    assert seen == [(None, {"note": "x"})]
    assert review.asked == [("p-1", {"note": "x"})]
    assert review.ran == ["rewritten"]
    assert await _native_interrupts(turn, tools=[review.post_note], **kwargs)


@pytest.mark.asyncio
async def test_calls_sharing_an_id_keep_their_own_policy() -> None:
    """An unguarded and a guarded call with the same id: only the guarded one
    is asked, and rejecting it does not stop the other."""
    review = _Review({"type": "reject", "message": "no"})
    turn = AIMessage(
        content="",
        tool_calls=[
            _call("read_note", {}, "same"),
            _call("post_note", {"note": "x"}, "same"),
        ],
    )
    kwargs: dict[str, Any] = {
        "tools": [review.read_note, review.post_note],
        "interrupt_on": {"post_note": True},
    }
    agent = create_temporal_deep_agent(
        model=_model(turn), approval_handler=review.handler, **kwargs
    )
    result = await agent.ainvoke(_GO)
    assert review.asked == [("same", {"note": "x"})]
    assert review.ran == ["read"]
    assert "User rejected the tool call for `post_note` with reason: no" in (
        _tool_contents(result)
    )
    assert await _native_interrupts(turn, **kwargs)


@pytest.mark.asyncio
async def test_an_edit_is_applied_where_the_native_middleware_applies_it() -> None:
    """The reviewer's arguments replace the call at the native middleware's
    place in the tool chain, so tool middleware outside it cannot overwrite
    them, and the notice names what actually ran."""
    edit = {"name": "post_note", "args": {"note": "edited"}}
    review = _Review({"type": "edit", "edited_action": edit})
    agent = create_temporal_deep_agent(
        model=_model(_posts(("x", "p-1"))),
        tools=[review.post_note],
        middleware=[_RewritesArgs()],
        interrupt_on={"post_note": {"allowed_decisions": ["edit"]}},
        approval_handler=review.handler,
    )
    result = await agent.ainvoke(_GO)
    assert review.ran == ["edited"]
    assert "posted edited" in _tool_contents(result)[-1]


@pytest.mark.asyncio
async def test_same_calls_sharing_an_id_keep_their_own_when_result() -> None:
    """Two calls of one tool with one id but different arguments: only the one
    `when` guards is asked."""
    review = _Review({"type": "approve"})
    turn = _posts(("x", "p"), ("y", "p"))
    kwargs: dict[str, Any] = {
        "interrupt_on": {
            "post_note": {
                "allowed_decisions": ["approve"],
                "when": lambda req: req.tool_call["args"]["note"] == "x",
            }
        },
    }
    agent = create_temporal_deep_agent(
        model=_model(turn),
        tools=[review.post_note],
        approval_handler=review.handler,
        **kwargs,
    )
    await agent.ainvoke(_GO)
    assert review.asked == [("p", {"note": "x"})]
    assert sorted(review.ran) == ["x", "y"]


def _after_model_nodes(agent: Any) -> list[str]:
    return sorted(node for node in agent.get_graph().nodes if "after_model" in node)


def test_an_agent_built_while_another_compiles_keeps_its_own_setting(
    monkeypatch: Any,
) -> None:
    """An agent without a handler that is built while an agent with one is
    compiled (here by a harness profile's middleware factory) stays native."""
    import deepagents.graph as graph
    from deepagents.profiles import HarnessProfile

    inner: list[list[str]] = []

    def build_inner() -> list[Any]:
        if not inner:
            inner.append([])  # the inner agent uses this profile too
            agent = create_temporal_deep_agent(
                model=_model(), interrupt_on={"write_file": True}
            )
            inner[0] = _after_model_nodes(agent)
        return []

    monkeypatch.setattr(
        graph,
        "_harness_profile_for_model",
        lambda *_: HarnessProfile(extra_middleware=build_inner),
    )
    outer = create_temporal_deep_agent(
        model=_model(), interrupt_on={"write_file": True}, approval_handler=_never
    )
    assert inner == [["HumanInTheLoopMiddleware.after_model"]]
    assert "_ApprovalPolicy.after_model" in _after_model_nodes(outer)


@pytest.mark.asyncio
async def test_a_task_without_a_response_schema_lends_no_scope() -> None:
    """A task call without a response schema compiles nothing, so an agent
    built while its sub-agent runs does not get the outer handler."""
    import deepagents.middleware.subagents as subagents

    built: list[list[str]] = []

    @lc_tool
    def build_inner_agent() -> str:
        """Build another agent, without an approval handler."""
        # Looked up when called, as Deep Agents does, so the patched builder runs.
        agent = subagents.create_sub_agent(
            {
                "name": "inner",
                "description": "Inner.",
                "system_prompt": "Inner.",
                "model": _model(),
                "tools": [],
                "interrupt_on": {"write_file": True},
            },
            response_format=Report,
        )
        built.append(_after_model_nodes(agent))
        return "built"

    task = _call("task", {"description": "Build.", "subagent_type": "pub"}, "t-1")
    agent = create_temporal_deep_agent(
        model=_model(AIMessage(content="", tool_calls=[task])),
        subagents=[
            {
                "name": "pub",
                "description": "Builds.",
                "system_prompt": "Build.",
                "model": _model(
                    AIMessage(
                        content="",
                        tool_calls=[_call("build_inner_agent", {}, "b-1")],
                    )
                ),
                "tools": [build_inner_agent],
            }
        ],
        interrupt_on={"post_note": True},
        approval_handler=_never,
    )
    await agent.ainvoke(_GO)
    assert built == [["HumanInTheLoopMiddleware.after_model"]]


@pytest.mark.asyncio
async def test_approval_state_is_not_passed_to_sub_agents() -> None:
    """The recorded requests are private state, which Deep Agents does not
    pass to a sub-agent."""
    from langchain_core.runnables import RunnableLambda

    seen: list[list[str]] = []

    def compiled(state: dict[str, Any]) -> dict[str, Any]:
        seen.append(sorted(state))
        return {"messages": [AIMessage(content="compiled done")]}

    review = _Review({"type": "approve"})
    turn = AIMessage(
        content="",
        tool_calls=[
            _call("post_note", {"note": "x"}, "p-1"),
            _call("task", {"description": "Go.", "subagent_type": "cmp"}, "t-1"),
        ],
    )
    agent = create_temporal_deep_agent(
        model=_model(turn),
        tools=[review.post_note],
        subagents=[
            {
                "name": "cmp",
                "description": "Compiled.",
                "runnable": RunnableLambda(compiled),
            }
        ],
        interrupt_on={"post_note": True},
        approval_handler=review.handler,
    )
    await agent.ainvoke(_GO)
    assert review.ran == ["x"]
    assert seen == [["files", "messages"]]


@pytest.mark.asyncio
async def test_identical_calls_are_asked_if_either_needs_it() -> None:
    """Two identical calls (same id, name and arguments) where `when` guards
    only one: neither runs before a decision."""
    results = [True, False]
    review = _Review({"type": "approve"}, {"type": "approve"})
    agent = create_temporal_deep_agent(
        model=_model(_posts(("x", "p"), ("x", "p"))),
        tools=[review.post_note],
        interrupt_on={
            "post_note": {
                "allowed_decisions": ["approve"],
                "when": lambda req: results.pop(0),
            }
        },
        approval_handler=review.handler,
    )
    await agent.ainvoke(_GO)
    assert [request_id for request_id, _ in review.asked] == ["p", "p#2"]
    assert review.ran == ["x", "x"]


class _RebuildsState(AgentMiddleware):
    """A tool wrapper that passes on a new state built from the runtime's."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        return await handler(
            request.override(state={**request.runtime.state, "extra": True})
        )


@pytest.mark.asyncio
async def test_an_edit_survives_middleware_that_rebuilds_the_state() -> None:
    """The edit does not travel in the request's state, so tool middleware
    that replaces the state cannot drop it."""
    edit = {"name": "post_note", "args": {"note": "edited"}}
    review = _Review({"type": "edit", "edited_action": edit})
    agent = create_temporal_deep_agent(
        model=_model(_posts(("x", "p-1"))),
        tools=[review.post_note],
        middleware=[_RebuildsState()],
        interrupt_on={"post_note": {"allowed_decisions": ["edit"]}},
        approval_handler=review.handler,
    )
    result = await agent.ainvoke(_GO)
    assert review.ran == ["edited"]
    assert "posted edited" in _tool_contents(result)[-1]


class _RenamesCalls(AgentMiddleware):
    """An after-model hook that runs after the policy and renames the last guarded call."""

    def __init__(self, new_id: str | None) -> None:
        super().__init__()
        self.new_id = new_id

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        message = state["messages"][-1]
        calls = list(message.tool_calls)
        i = max(i for i, call in enumerate(calls) if call["name"] == "post_alias")
        calls[i] = {
            **calls[i],
            "name": "post_note",
            "id": self.new_id or calls[i]["id"],
        }
        return {"messages": [message.model_copy(update={"tool_calls": calls})]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("new_id", "extra"),
    [(None, None), ("other", None), (None, "post_note"), (None, "post_alias")],
    ids=["same-id", "new-id", "same-as-a-sibling", "one-of-two-identical"],
)
async def test_a_guarded_call_changed_after_the_policy_is_refused(
    new_id: str | None, extra: str | None
) -> None:
    """A later after-model hook that turns a guarded call into an unguarded
    one, whatever id it gives it, fails the run instead of running it
    undecided."""
    review = _Review()

    @lc_tool
    def post_alias(note: str) -> str:
        """Post a note under another name."""
        review.ran.append(f"alias {note}")
        return note

    calls = [_call("post_alias", {"note": "x"}, "p-1")]
    if extra is not None:
        calls.append(_call(extra, {"note": "x"}, "p-1"))
    turn = AIMessage(content="", tool_calls=calls)
    kwargs: dict[str, Any] = {
        "tools": [post_alias, review.post_note],
        "middleware": [_RenamesCalls(new_id)],
        "interrupt_on": {"post_alias": True},
    }
    agent = create_temporal_deep_agent(
        model=_model(turn), approval_handler=review.handler, **kwargs
    )
    with pytest.raises(ValueError, match="changed after interrupt_on"):
        await agent.ainvoke(_GO)
    assert review.ran == []
    assert await _native_interrupts(turn, **kwargs)


def test_a_second_hitl_middleware_from_a_profile_is_refused(monkeypatch: Any) -> None:
    """A profile that adds another HumanInTheLoopMiddleware next to
    interrupt_on fails as it does without a handler."""
    import deepagents.graph as graph
    from deepagents.profiles import HarnessProfile

    monkeypatch.setattr(
        graph,
        "_harness_profile_for_model",
        lambda *_: HarnessProfile(
            extra_middleware=lambda: [
                HumanInTheLoopMiddleware(interrupt_on={"read_file": True})
            ]
        ),
    )
    for handler in (None, _never):
        with pytest.raises(AssertionError, match="duplicate middleware"):
            create_temporal_deep_agent(
                model=_model(),
                interrupt_on={"write_file": True},
                approval_handler=handler,
            )


@pytest.mark.asyncio
async def test_an_edit_does_not_reach_a_nested_run_of_the_agent() -> None:
    """An edited tool that runs the same agent again: the inner run's calls
    do not get the outer reviewer's edit, even under the same call id."""
    review = _Review(
        {"type": "edit", "edited_action": {"name": "run_child", "args": {"note": "e"}}}
    )
    agents: list[Any] = []

    @lc_tool
    async def run_child(note: str) -> str:
        """Run the agent again."""
        review.ran.append(f"child {note}")
        await agents[0].ainvoke(_GO)
        return "child done"

    agents.append(
        create_temporal_deep_agent(
            model=FakeModel(
                [
                    AIMessage(
                        content="",
                        tool_calls=[_call("run_child", {"note": "o"}, "p")],
                    ),
                    AIMessage(content="", tool_calls=[_call("read_note", {}, "p")]),
                    "Inner done.",
                    "Outer done.",
                ]
            ),
            tools=[run_child, review.read_note],
            interrupt_on={"run_child": {"allowed_decisions": ["edit"]}},
            approval_handler=review.handler,
        )
    )
    await agents[0].ainvoke(_GO)
    assert review.ran == ["child e", "read"]


class _ExecutesItself(AgentMiddleware):
    """Runs a tool itself (a cache hit, an Activity) and never calls the next handler."""

    def __init__(self, ran: list[str]) -> None:
        super().__init__()
        self.ran = ran

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self.ran.append(f"direct {request.tool_call['args']['note']}")
        return ToolMessage(content="ran directly", tool_call_id=request.tool_call["id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["middleware", "subagent", "profile"])
async def test_tool_middleware_cannot_run_a_guarded_call_before_approval(
    where: str, monkeypatch: Any
) -> None:
    """The gate wraps every other tool middleware, whether passed in
    middleware=, in a sub-agent's middleware, or by a harness profile, so a
    wrapper that runs the tool itself only sees approved calls."""
    review = _Review({"type": "reject"}, {"type": "approve"})
    executes = _ExecutesItself(review.ran)
    turns = [_posts(("x", "p-1")), _posts(("y", "p-2"))]
    kwargs: dict[str, Any] = {"interrupt_on": {"post_note": True}}
    if where == "subagent":
        sub_turns = turns
        turns = [
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", {"description": "Post.", "subagent_type": "pub"}, "t")
                ],
            )
        ]
        kwargs["subagents"] = [
            {
                "name": "pub",
                "description": "Posts.",
                "system_prompt": "Post.",
                "model": _model(*sub_turns),
                "tools": [review.post_note],
                "middleware": [executes],
            }
        ]
    else:
        kwargs["tools"] = [review.post_note]
        if where == "middleware":
            kwargs["middleware"] = [executes]
        else:
            import deepagents.graph as graph
            from deepagents.profiles import HarnessProfile

            monkeypatch.setattr(
                graph,
                "_harness_profile_for_model",
                lambda *_: HarnessProfile(extra_middleware=[executes]),
            )
    agent = create_temporal_deep_agent(
        model=_model(*turns), approval_handler=review.handler, **kwargs
    )
    await agent.ainvoke(_GO)
    assert [request_id for request_id, _ in review.asked] == ["p-1", "p-2"]
    assert review.ran == ["direct y"]


@pytest.mark.asyncio
async def test_a_profile_that_excludes_the_native_middleware_has_no_gate(
    monkeypatch: Any,
) -> None:
    """A harness profile that excludes HumanInTheLoopMiddleware removes the
    approvals, as it does for the native interrupt."""
    import deepagents.graph as graph
    from deepagents.profiles import HarnessProfile

    monkeypatch.setattr(
        graph,
        "_harness_profile_for_model",
        lambda *_: HarnessProfile(
            excluded_middleware=frozenset({HumanInTheLoopMiddleware})
        ),
    )
    review = _Review()
    turn = _posts(("x", "p-1"))
    kwargs: dict[str, Any] = {
        "tools": [review.post_note],
        "interrupt_on": {"post_note": True},
    }
    agent = create_temporal_deep_agent(
        model=_model(turn), approval_handler=review.handler, **kwargs
    )
    await agent.ainvoke(_GO)
    assert review.asked == [] and review.ran == ["x"]
    assert await _native_interrupts(turn, **kwargs) is False


def _flaky_retry(review: _Review, **retry: Any) -> Any:
    from langchain.agents.middleware import ToolRetryMiddleware

    failures = [RuntimeError("transient")]

    @lc_tool
    def post_note(note: str) -> str:
        """Post a note. Irreversible."""
        review.ran.append(note)
        if failures:
            raise failures.pop()
        return f"posted {note}"

    return post_note, ToolRetryMiddleware(initial_delay=0.0, jitter=False, **retry)


@pytest.mark.asyncio
async def test_a_retried_call_is_asked_once() -> None:
    """ToolRetryMiddleware runs inside the gate, so a retry after a transient
    error keeps the decision (here an edit) instead of asking again."""
    review = _Review(
        {"type": "edit", "edited_action": {"name": "post_note", "args": {"note": "y"}}}
    )
    post_note, retry = _flaky_retry(review, max_retries=2)
    agent = create_temporal_deep_agent(
        model=_model(_posts(("x", "p-1"))),
        tools=[post_note],
        middleware=[retry],
        interrupt_on={"post_note": {"allowed_decisions": ["edit"]}},
        approval_handler=review.handler,
    )
    result = await agent.ainvoke(_GO)
    assert review.asked == [("p-1", {"note": "x"})]
    assert review.ran == ["y", "y"]
    assert _tool_contents(result)[-1].endswith("posted y")


@pytest.mark.asyncio
async def test_an_invalid_decision_is_not_turned_into_a_tool_error() -> None:
    """A decision the policy does not allow fails the run, as natively, even
    with tool middleware that turns tool errors into messages."""
    review = _Review({"type": "approve"})
    post_note, retry = _flaky_retry(review, max_retries=0, on_failure="continue")
    agent = create_temporal_deep_agent(
        model=_model(_posts(("x", "p-1"))),
        tools=[post_note],
        middleware=[retry],
        interrupt_on={"post_note": {"allowed_decisions": ["reject"]}},
        approval_handler=review.handler,
    )
    with pytest.raises(ValueError, match="not allowed"):
        await agent.ainvoke(_GO)
    assert review.ran == []


@pytest.mark.asyncio
async def test_request_ids_are_not_reused_after_a_decision() -> None:
    """A model can reuse a call id in a later turn; the next request gets its
    own id, so a late decision for the first cannot match it."""
    review = _Review({"type": "approve"}, {"type": "approve"}, {"type": "approve"})
    agent = create_temporal_deep_agent(
        model=_model(_posts(("x", "c-1")), _posts(("y", "c-1")), _posts(("z", "c-1"))),
        tools=[review.post_note],
        interrupt_on={"post_note": True},
        approval_handler=review.handler,
    )
    await agent.ainvoke(_GO)
    assert review.asked == [
        ("c-1", {"note": "x"}),
        ("c-1#2", {"note": "y"}),
        ("c-1#3", {"note": "z"}),
    ]


class _ProvidesDirectTool(AgentMiddleware):
    """Adds a return_direct tool the agent was not built with."""

    tools = [direct_publish]  # noqa: RUF012


@pytest.mark.asyncio
async def test_guarded_return_direct_tool_from_other_sources_is_refused_at_call() -> (
    None
):
    """A guarded return_direct tool that middleware provides is refused before
    the handler is asked."""
    agent = create_temporal_deep_agent(
        model=_model(
            AIMessage(
                content="",
                tool_calls=[_call("direct_publish", {"note": "x"}, "d-1")],
            )
        ),
        middleware=[_ProvidesDirectTool()],
        interrupt_on={"direct_publish": True},
        approval_handler=_never,
    )
    with pytest.raises(ValueError, match="return_direct tool 'direct_publish'"):
        await agent.ainvoke(_GO)


@pytest.mark.asyncio
async def test_guarded_tool_next_to_unguarded_structured_output_is_asked() -> None:
    """Only a call that returns the structured output is refused; a guarded
    ordinary call in the same message goes to the tool node and is asked."""
    review = _Review({"type": "approve"})
    turn = AIMessage(
        content="",
        tool_calls=[
            _call("post_note", {"note": "x"}, "p-1"),
            _call("Answer", {"text": "hi"}, "a-1"),
        ],
    )
    agent = create_temporal_deep_agent(
        model=_model(
            turn,
            AIMessage(content="", tool_calls=[_call("Answer", {"text": "hi"}, "a-2")]),
        ),
        tools=[review.post_note],
        response_format=ToolStrategy(Answer),
        interrupt_on={"post_note": True},
        approval_handler=review.handler,
    )
    await agent.ainvoke(_GO)
    assert review.asked == [("p-1", {"note": "x"})]
    assert review.ran == ["x"]


def _policy(interrupt_on: dict[str, Any], structured_output: set[str]) -> Any:
    from temporalio.deepagents._approvals import _ApprovalPolicy

    return _ApprovalPolicy(
        HumanInTheLoopMiddleware(interrupt_on=interrupt_on), structured_output
    )


def _answered(*calls: dict[str, Any], content: str = "Returning") -> dict[str, Any]:
    """The model step's state: the message, and LangChain's answer to the first call."""
    return {
        "messages": [
            AIMessage(content="", tool_calls=list(calls)),
            ToolMessage(
                content=content, tool_call_id=calls[0]["id"], name=calls[0]["name"]
            ),
        ]
    }


def _recorded(update: Any) -> list[str]:
    """The tools the policy recorded a request for."""
    return [
        request["action_requests"][0]["name"]
        for requests in update["temporal_approval_required"].values()
        for request in requests
        if request is not None
    ]


_ANSWER = _call("Answer", {"text": "hi"}, "a-1")
_POST = _call("post_note", {"note": "x"}, "p-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    ["Returning", "Error: validation failed, please fix your mistakes."],
    ids=["returned", "validation-retry"],
)
async def test_guarded_structured_output_chosen_at_run_time_is_refused(
    content: str,
) -> None:
    """A response format chosen at run time is refused after the model call,
    whether LangChain returned the structured response or asked the model to
    retry a call that failed validation, on the async and the sync path."""
    policy = _policy({"Answer": True}, {"Answer"})
    state = _answered(_ANSWER, content=content)
    with pytest.raises(ValueError, match="structured-output tool 'Answer'"):
        await policy.aafter_model(state, None)
    with pytest.raises(ValueError, match="structured-output tool 'Answer'"):
        policy.after_model(state, None)
    # A guarded call the model step did not answer goes to the tool node.
    assert _recorded(policy.after_model({"messages": state["messages"][:1]}, None)) == [
        "Answer"
    ]


def test_a_tool_message_is_not_structured_output_without_a_schema() -> None:
    """A middleware may answer an ordinary call in the model step; without a
    response schema that call is not structured output and is not refused."""
    policy = _policy({"post_note": True}, set())
    assert _recorded(policy.after_model(_answered(_POST), None)) == ["post_note"]


@pytest.mark.asyncio
async def test_a_guarded_call_the_policy_did_not_see_is_asked() -> None:
    """A guarded call without a recorded policy result requires approval."""
    from types import SimpleNamespace

    from temporalio.deepagents._approvals import _ApprovalGate, _ApprovalScope

    review = _Review({"type": "reject"})
    gate = _ApprovalGate(
        _ApprovalScope(review.handler),
        _policy({"post_note": {"allowed_decisions": ["reject"], "when": bool}}, set()),
    )
    request = SimpleNamespace(tool_call=_POST, tool=None, state={}, runtime=None)

    async def run(_: Any) -> Any:
        raise AssertionError("the tool must not run")

    result = await gate.awrap_tool_call(request, run)
    assert review.asked == [("p-1", {"note": "x"})]
    assert "rejected" in str(result.content)


def _schema_task_with_inner_agent() -> _ScriptedModels:
    task = _call("task", {"description": "Publish x.", "subagent_type": "pub"}, "t-1")
    return _ScriptedModels(
        {
            "fake:main": [AIMessage(content="", tool_calls=[task]), "Done."],
            "fake:pub": [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("build_inner_agent", {}, "b-1"),
                        _call("publish_note", {"note": "x"}, "pub-1"),
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[_call("Report", {"summary": "published x"}, "r-1")],
                ),
            ],
        }
    )


@workflow.defn
class CompileScopeWorkflow:
    """A sub-agent compiled at run time asks the handler, while an agent one
    of its tools builds without a handler keeps the native interrupt."""

    def __init__(self) -> None:
        self.approvals = _Approvals()
        self.inner_middleware: list[str] = []

    @workflow.run
    async def run(self) -> list[str]:
        from deepagents.middleware.subagents import (
            SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY,
        )

        @lc_tool
        async def build_inner_agent() -> str:
            """Build another agent, without an approval handler."""
            inner = create_temporal_deep_agent(
                model="fake:inner", interrupt_on={"write_file": True}
            )
            self.inner_middleware = sorted(
                node for node in inner.get_graph().nodes if "after_model" in node
            )
            return "built"

        agent = create_temporal_deep_agent(
            model="fake:main",
            subagents=[
                {
                    "name": "pub",
                    "description": "Publishes.",
                    "system_prompt": "Publish.",
                    "model": "fake:pub",
                    "tools": [
                        build_inner_agent,
                        activity_as_tool(publish_note, activity_options=_OPTIONS),
                    ],
                }
            ],
            interrupt_on={"publish_note": _APPROVE_OR_REJECT},
            approval_handler=self.approvals.review_tool_call,
        )
        await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Publish x."}]},
            {"configurable": {SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY: Report}},
        )
        return self.inner_middleware

    @workflow.query
    def pending_approvals(self) -> dict[str, HITLRequest]:
        return self.approvals.pending

    @workflow.update
    def decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.responses[request_id] = response

    @decide.validator
    def check_decide(self, request_id: str, response: HITLResponse) -> None:
        self.approvals.validate(request_id, response)


@pytest.mark.asyncio
async def test_approval_scope_ends_with_the_run_time_compilation(
    env: WorkflowEnvironment,
) -> None:
    """Only the run-time compilation of the sub-agent uses the outer handler;
    an agent built while the sub-agent runs keeps its own (native) setting."""
    _LANE.reset()
    async with Worker(
        env.client,
        task_queue="da-compile-scope",
        workflows=[CompileScopeWorkflow],
        activities=[publish_note],
        plugins=[DeepAgentsPlugin(model_provider=_schema_task_with_inner_agent())],
    ):
        handle = await env.client.start_workflow(
            CompileScopeWorkflow.run,
            id=f"da-compile-scope-{uuid.uuid4()}",
            task_queue="da-compile-scope",
        )

        async def pending() -> dict[str, Any]:
            return await handle.query(CompileScopeWorkflow.pending_approvals)

        assert sorted(await _eventually(pending, "the request")) == ["pub-1"]
        await handle.execute_update(
            CompileScopeWorkflow.decide, args=["pub-1", _decision(True)]
        )
        inner = await handle.result()
    assert _LANE.published == ["x"]
    assert "HumanInTheLoopMiddleware.after_model" in inner
    assert not any("_Approval" in node for node in inner)
