"""ClaudeSDKClient in a Workflow, with the bundled Claude Code on the Worker."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import signal
import sys
import threading
import uuid
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from temporalio import activity
from temporalio.api.common.v1 import WorkflowExecution
from temporalio.api.enums.v1 import EventType
from temporalio.api.workflowservice.v1 import ResetWorkflowExecutionRequest
from temporalio.claude_agent_sdk import (
    ClaudeAgentSDKPlugin,
    ConnectActivityInput,
    ConnectionHooks,
    Output,
    SubprocessConnector,
)
from temporalio.claude_agent_sdk._constants import (
    CLOSE_OPTIONS,
    CONNECT_OPTIONS,
    END_INPUT_OPTIONS,
    MAX_RECONNECTS_PER_TURN,
    READ_OPTIONS,
    WRITE,
    WRITE_OPTIONS,
)
from temporalio.client import WorkflowFailureError, WorkflowHandle
from temporalio.contrib.workflow_streams import WorkflowStreamClient
from temporalio.exceptions import ActivityError, ApplicationError, CancelledError
from temporalio.worker import (
    ActivityInboundInterceptor,
    ExecuteActivityInput,
    Interceptor,
    Replayer,
    Worker,
)
from tests.helpers.harness import (
    ANSWERS,
    CLAUDE,
    WRITE_IT_MESSAGES,
    Harness,
    example_chat,
    say,
)
from tests.helpers.workflows import (
    Chat,
    ChatWorkflow,
    CliRunWorkflow,
    ForkingWorkflow,
    Hook,
    OneShotWorkflow,
    PromptOnConnectWorkflow,
    ReconnectingWorkflow,
    StreamingWorkflow,
    bash,
    tool_use,
    until,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not CLAUDE.is_file(),
    reason="needs sh and the Claude Agent SDK's bundled Claude Code",
)

# What Claude Code tells the model about a call an interrupt stopped.
REJECTED = (
    "The user doesn't want to proceed with this tool use. The tool use was rejected "
    "(eg. if it was a file edit, the new_string was NOT written to the file). STOP "
    "what you are doing and wait for the user to tell you how to proceed."
)


def tool_results(messages: list[Any]) -> list[Any]:
    return [block for m in messages if m[0] == "UserMessage" for block in m[1:]]


def asked_about(messages: list[Any]) -> list[str]:
    return [m[1] for m in messages if m[0] == "Ask"]


def results(messages: list[Any]) -> list[Any]:
    """Each turn's result: its text, and its subtype if it failed."""
    return [m[1:] for m in messages if m[0] == "Result"]


# ANSWERS and "two". "two" first: a turn after an interrupted one has the tool's result too.
WRITE_IT_AND_TWO = {"two": "Two.", **ANSWERS}


def notes(harness: Harness) -> Path:
    """notes.txt in the workspace."""
    return harness.workspace / "notes.txt"


async def test_each_prompt_is_a_turn_of_one_conversation(harness: Harness) -> None:
    answers = {**ANSWERS, "bye": "Bye."}

    messages = await harness.run(answers, ["write it", "bye"])

    # Each of the CLI's messages reaches the Claude Agent SDK once.
    assert [m for m in messages if m[0] != "Ask"] == [
        *WRITE_IT_MESSAGES,
        ["AssistantMessage", ["Bye."]],
        ["Result", "Bye."],
    ]
    assert harness.asked == ["write it", "tool_result:toolu_1", "bye"]
    # One CLI serves both turns.
    assert len(harness.cli_pids()) == 1


async def test_closing_the_client_while_a_read_runs_logs_no_error(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    await harness.run(ANSWERS, ["write it"], close_after=1)

    assert "Fatal error in message reader" not in caplog.text


class LosesTheFirstPromptWrite(Interceptor):
    """Fails the first prompt's write after Claude Code got it, as if its result was lost, so Temporal retries it."""

    def __init__(self) -> None:
        self.lost = False

    def intercept_activity(
        self, next: ActivityInboundInterceptor
    ) -> ActivityInboundInterceptor:
        return _LosesTheFirstPromptWrite(next, self)


class _LosesTheFirstPromptWrite(ActivityInboundInterceptor):
    def __init__(
        self, next: ActivityInboundInterceptor, root: LosesTheFirstPromptWrite
    ) -> None:
        super().__init__(next)
        self.root = root

    async def execute_activity(self, input: ExecuteActivityInput) -> Any:
        result = await self.next.execute_activity(input)
        is_prompt = '"type": "user"' in getattr(input.args[-1], "text", "")
        if activity.info().activity_type == WRITE and is_prompt and not self.root.lost:
            self.root.lost = True
            raise ApplicationError("The write's result was lost")
        return result


async def test_a_prompt_whose_write_is_retried_runs_once(harness: Harness) -> None:
    lost = LosesTheFirstPromptWrite()
    harness.interceptors = [lost]

    messages = await harness.run({"hello": "Hi.", "bye": "Bye."}, ["hello", "bye"])

    assert lost.lost
    # A second "hello" would run before "bye".
    assert results(messages) == [["Hi."], ["Bye."]]
    assert harness.asked == ["hello", "bye"]


class LosesTheFirstHandshake(Interceptor):
    def __init__(self) -> None:
        self.lost = False

    def intercept_activity(
        self, next: ActivityInboundInterceptor
    ) -> ActivityInboundInterceptor:
        return _LosesTheFirstHandshake(next, self)


class _LosesTheFirstHandshake(ActivityInboundInterceptor):
    def __init__(
        self, next: ActivityInboundInterceptor, root: LosesTheFirstHandshake
    ) -> None:
        super().__init__(next)
        self.root = root

    async def execute_activity(self, input: ExecuteActivityInput) -> Any:
        is_write = activity.info().activity_type == WRITE
        if is_write and not self.root.lost and '"initialize"' in input.args[1].text:
            self.root.lost = activity.info().attempt >= 3
            raise ApplicationError("Claude Code's Worker is gone")

        return await self.next.execute_activity(input)


async def test_losing_claude_code_during_the_handshake_starts_it_again(
    harness: Harness,
) -> None:
    lost = LosesTheFirstHandshake()
    harness.interceptors = [lost]

    messages = await harness.run({"hello": "Hi."}, ["hello"], recover=True)

    assert lost.lost
    assert results(messages) == [["Hi."]]
    assert harness.asked == ["hello"]
    assert len(harness.cli_pids()) == 2


async def test_a_session_started_with_its_own_id_resumes_after_losing_claude_code(
    harness: Harness,
) -> None:
    reached, release = threading.Event(), threading.Event()

    def answer_after_the_crash(_: dict[str, Any]) -> str:
        if not reached.is_set():
            reached.set()
            release.wait(30)
        return "Bye."

    async def crash_during_the_call() -> None:
        await until(reached.is_set)
        harness.kill_processes()
        release.set()

    crash = asyncio.create_task(crash_during_the_call())
    messages = await harness.run(
        {"hello": "Hi.", "bye": answer_after_the_crash},
        ["hello", "bye"],
        recover=True,
        session_id=str(uuid.uuid4()),
    )
    await crash

    assert results(messages) == [["Hi."], ["Bye."]]
    assert harness.asked == ["hello", "bye", "bye"]


async def test_a_denied_tool_does_not_run_and_the_model_reads_why(
    harness: Harness,
) -> None:
    messages = await harness.run(ANSWERS, ["write it"], approve=False)

    assert asked_about(messages) == ["toolu_1"]
    assert tool_results(messages) == [["toolu_1", "A person denied it", True]]
    assert not notes(harness).exists()


async def until_a_person_is_asked(handle: WorkflowHandle[Any, Any]) -> None:
    """Wait until the chat waits on a person to decide a tool call."""
    while not await handle.query(ChatWorkflow.pending_approvals):
        await asyncio.sleep(0.05)


@pytest.fixture
def fast_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Notice a lost Worker in seconds: an Activity on its private task queue waits 1 second to start."""
    for options in (
        CONNECT_OPTIONS,
        WRITE_OPTIONS,
        READ_OPTIONS,
        END_INPUT_OPTIONS,
        CLOSE_OPTIONS,
    ):
        monkeypatch.setitem(options, "schedule_to_start_timeout", timedelta(seconds=1))


def write_it_each_time() -> dict[str, Any]:
    """Answers for "write it" that call the tool under a new ID each time, so a repeated turn asks again."""
    ids = itertools.count(1)
    return {
        "write it": lambda _: bash(f"toolu_{next(ids)}", "echo hi >> notes.txt"),
        "tool_result:": "Wrote it.",
    }


CLAUDE_CODE_CRASHES = [
    pytest.param(signal.SIGTERM, id="soft"),
    pytest.param(getattr(signal, "SIGKILL", signal.SIGTERM), id="hard"),
]


@pytest.mark.parametrize("sig", CLAUDE_CODE_CRASHES)
@pytest.mark.usefixtures("fast_timeouts")
async def test_losing_claude_code_during_a_model_call_repeats_the_turn(
    harness: Harness, sig: int
) -> None:
    reached, release = threading.Event(), threading.Event()

    def answer_after_the_crash(_: dict[str, Any]) -> str:
        if not reached.is_set():
            reached.set()
            release.wait(30)
        return "Hi."

    async def crash_during_the_call() -> None:
        await until(reached.is_set)
        harness.kill_processes(sig)
        release.set()

    crash = asyncio.create_task(crash_during_the_call())
    messages = await harness.run(
        {"hello": answer_after_the_crash}, ["hello"], recover=True
    )
    await crash

    assert results(messages) == [["Hi."]]
    if sig == signal.SIGTERM and harness.asked == ["hello"]:
        # Claude Code 2.1.330 finishes the call in flight on SIGTERM.
        assert len(harness.cli_pids()) == 1
        return
    assert harness.asked == ["hello", "hello"]
    assert len(harness.cli_pids()) == 2


@pytest.mark.parametrize("sig", CLAUDE_CODE_CRASHES)
@pytest.mark.usefixtures("fast_timeouts")
async def test_losing_claude_code_while_a_person_decides_cancels_the_ask_and_repeats_the_turn(
    harness: Harness, sig: int
) -> None:
    async def crash_once_asked() -> None:
        await until(lambda: harness.pending)
        harness.kill_processes(sig)

    crash = asyncio.create_task(crash_once_asked())
    messages = await harness.run(
        write_it_each_time(), ["write it"], decide_after=2, recover=True
    )
    await crash

    assert asked_about(messages) == ["toolu_1", "toolu_2"]
    assert ["Cancelled", "toolu_1"] in messages
    assert results(messages) == [["Wrote it."]]
    assert notes(harness).read_text() == "hi\n"


@pytest.mark.usefixtures("fast_timeouts")
async def test_losing_the_worker_while_a_person_decides_repeats_the_turn_on_another(
    harness: Harness,
) -> None:
    harness.answers = write_it_each_time()
    chat = Chat(["write it"], str(harness.cli_path), recover=True)
    task_queue = str(uuid.uuid4())

    def worker() -> Worker:
        return Worker(
            harness.client,
            task_queue=task_queue,
            workflows=[ChatWorkflow],
            plugins=[ClaudeAgentSDKPlugin()],
        )

    async with worker():
        handle = await harness.client.start_workflow(
            ChatWorkflow.run, chat, id=task_queue, task_queue=task_queue
        )
        await until_a_person_is_asked(handle)
    assert harness.running() == []

    async with worker():
        while not await handle.query(ChatWorkflow.pending_approvals) == ["toolu_2"]:
            await asyncio.sleep(0.05)
        await handle.execute_update(ChatWorkflow.decide, args=["toolu_2", True])
        messages = await handle.result()

    assert asked_about(messages) == ["toolu_1", "toolu_2"]
    assert ["Cancelled", "toolu_1"] in messages
    assert results(messages) == [["Wrote it."]]
    assert notes(harness).read_text() == "hi\n"
    replayer = Replayer(workflows=[ChatWorkflow], plugins=[ClaudeAgentSDKPlugin()])
    await replayer.replay_workflow(await handle.fetch_history())


async def test_a_worker_run_returns_once_the_plugin_stopped_claude_code(
    harness: Harness,
) -> None:
    # A program ends once run() returns, and asyncio.run cancels the tasks still
    # running, so the plugin's shutdown must finish first.
    harness.answers = ANSWERS
    chat = Chat(["write it"], str(harness.cli_path))
    task_queue = str(uuid.uuid4())
    tasks_before = asyncio.all_tasks()
    worker = Worker(
        harness.client,
        task_queue=task_queue,
        workflows=[ChatWorkflow],
        plugins=[ClaudeAgentSDKPlugin()],
    )
    running = asyncio.create_task(worker.run())
    handle = await harness.client.start_workflow(
        ChatWorkflow.run, chat, id=task_queue, task_queue=task_queue
    )
    await until_a_person_is_asked(handle)
    assert len(harness.running()) == 1

    await worker.shutdown()
    await running

    assert harness.running() == []
    assert asyncio.all_tasks() - tasks_before == set()


@pytest.mark.usefixtures("fast_timeouts")
async def test_claude_code_failing_on_its_own_after_a_crash_fails_the_workflow(
    harness: Harness,
) -> None:
    """Claude Code's own exit code (here 1, as when a session can't be resumed) isn't retried; a crash is."""
    pids = harness.root / "cli.pids"
    harness.set_cli(
        f'[ "$(wc -l < "{pids}")" -gt 1 ] && '
        "{ echo 'No conversation found' >&2; exit 1; }\n"
        f'exec "{CLAUDE}" "$@"'
    )
    reached, release = threading.Event(), threading.Event()

    def answer_after_the_crash(_: dict[str, Any]) -> str:
        reached.set()
        release.wait(30)
        return "Hi."

    async def crash_during_the_call() -> None:
        await until(reached.is_set)
        harness.kill_processes()
        release.set()

    crash = asyncio.create_task(crash_during_the_call())
    with pytest.raises(WorkflowFailureError) as raised:
        await harness.run({"hello": answer_after_the_crash}, ["hello"], recover=True)
    await crash

    error = raised.value.cause
    assert isinstance(error, ActivityError)
    assert isinstance(error.cause, ApplicationError)
    assert "exit code: 1" in error.cause.message
    # The crashed CLI and the one that failed on its own, not one per retry.
    assert len(harness.cli_pids()) == 2


async def test_a_failure_that_keeps_coming_back_reaches_the_caller(
    harness: Harness,
) -> None:
    connects = 0

    class UnavailableConnector:
        """Starts Claude Code as the default connector does, then fails every prompt with a retryable error."""

        async def connect(self, request: ConnectActivityInput) -> Any:
            nonlocal connects
            connects += 1
            transport = await SubprocessConnector().connect(request)
            write = transport.write

            async def unavailable(data: str) -> None:
                lines = [json.loads(line) for line in data.splitlines() if line]
                if any(line.get("type") == "user" for line in lines):
                    raise ApplicationError("The sandbox answered 503")
                await write(data)

            setattr(transport, "write", unavailable)
            return transport

    harness.plugin = ClaudeAgentSDKPlugin(connector=UnavailableConnector())

    with pytest.raises(WorkflowFailureError) as raised:
        await harness.run({}, ["one"], recover=True)

    error = raised.value.cause
    assert isinstance(error, ActivityError)
    assert isinstance(error.cause, ApplicationError)
    assert error.cause.message == "The sandbox answered 503"
    # The first connection and one per reconnect the turn allows, not forever.
    assert connects == 1 + MAX_RECONNECTS_PER_TURN


async def test_a_cli_that_cannot_run_fails_the_workflow(harness: Harness) -> None:
    harness.set_cli("echo bad flag >&2; exit 2")

    with pytest.raises(WorkflowFailureError) as raised:
        await harness.run({}, ["one"])

    error = raised.value.cause
    assert isinstance(error, ActivityError)
    assert isinstance(error.cause, ApplicationError)
    # Writing the prompt can see the exit first, or reading can see the output end.
    assert (
        "exit code: 2" in error.cause.message or "output ended" in error.cause.message
    )
    assert harness.running() == []


async def test_stderr_and_settings_reach_claude_code_as_in_the_sdk(
    harness: Harness,
) -> None:
    """The connector's stderr gets each line: without trailing whitespace, blank lines skipped, and the last one even without a newline. options.sandbox merges into options.settings."""
    settings = json.dumps({"permissions": {"deny": ["Bash"]}})
    harness.set_cli(
        f'printf "%s\\n" "$@" > "{harness.root}/args"; '
        "echo one >&2; echo >&2; sleep 0.5; printf 'two  ' >&2"
    )
    lines: list[str] = []
    harness.plugin = ClaudeAgentSDKPlugin(
        connector=SubprocessConnector(stderr=lines.append)
    )

    async with harness.start(CliRunWorkflow, str(harness.cli_path), settings) as handle:
        await handle.result()

    assert lines == ["one", "two"]
    args = (harness.root / "args").read_text().splitlines()
    assert json.loads(args[args.index("--settings") + 1]) == {
        "permissions": {"deny": ["Bash"]},
        "sandbox": {"enabled": True},
    }


async def test_the_example_chat_answers_each_message(harness: Harness) -> None:
    harness.answers = ANSWERS
    async with example_chat(harness.client) as handle:
        assert await say(handle, "write it") == "Wrote it."
        assert await say(handle, "read it") == "Read it."
        assert notes(harness).read_text() == "hi\n"
        assert harness.asked == [*ANSWERS]


async def test_a_denial_that_interrupts_ends_the_turn(harness: Harness) -> None:
    messages = await harness.run(
        WRITE_IT_AND_TWO, ["write it", "two"], approve=False, deny_interrupt=True
    )

    assert asked_about(messages) == ["toolu_1"]
    assert results(messages) == [[None, "error_during_execution"], ["Two."]]
    assert harness.asked == ["write it", "two"]
    assert not notes(harness).exists()


def delegate(harness: Harness) -> dict[str, Any]:
    """Answers for "delegate", which runs a foreground subagent whose tool call writes ``ran``."""
    agent = tool_use(
        "toolu_a",
        "Agent",
        description="Write",
        prompt="SUBTASK",
        subagent_type="general-purpose",
        run_in_background=False,
    )
    return {
        "delegate": agent,
        "SUBTASK": bash("toolu_b", f"echo x >> {harness.root / 'ran'}"),
        "tool_result:toolu_b": "Not asked.",
        "tool_result:toolu_a": "Stopped.",
    }


def agent_id(body: dict[str, Any]) -> str:
    """The subagent ID in the request's last tool result, from the Agent call."""
    result = [m for m in body["messages"] if m["role"] == "user"][-1]
    found = re.search(r"agentId: (\w+)", json.dumps(result))
    assert found is not None
    return found.group(1)


async def test_a_denial_that_interrupts_in_a_subagent_stops_the_subagent(
    harness: Harness,
) -> None:
    messages = await harness.run(
        delegate(harness),
        ["delegate"],
        approve=False,
        deny_interrupt=True,
        tools=["Agent", "Bash"],
        allowed_tools=["Agent"],
    )

    assert asked_about(messages) == ["toolu_b"]
    assert not (harness.root / "ran").exists()
    # The subagent asked the model nothing after the denied call; the main turn went on.
    assert harness.asked == ["delegate", "SUBTASK", "tool_result:toolu_a"]
    [[_, _, is_error]] = [b for b in tool_results(messages) if b[0] == "toolu_a"]
    assert is_error
    assert messages[-1] == ["Result", "Stopped."]
    assert len(harness.cli_pids()) == 1


async def test_an_interrupt_while_a_person_decides_ends_the_turn(
    harness: Harness,
) -> None:
    messages = await harness.run(
        WRITE_IT_AND_TWO,
        ["write it", "two"],
        decide_after=3600,
        interrupt_when=lambda: harness.pending,
    )

    assert [
        m for m in messages if m[0] != "AssistantMessage" or m[1][0] != "toolu_1"
    ] == [
        ["Ask", "toolu_1"],
        ["Cancelled", "toolu_1"],
        ["UserMessage", ["toolu_1", REJECTED, True]],
        ["UserMessage", ["[Request interrupted by user for tool use]"]],
        ["Result", None, "error_during_execution"],
        ["AssistantMessage", ["Two."]],
        ["Result", "Two."],
    ]
    assert harness.asked == ["write it", "two"]


async def test_cancelling_the_workflow_while_a_person_decides_stops_claude_code(
    harness: Harness,
) -> None:
    harness.answers = ANSWERS
    chat = Chat(["write it"], str(harness.cli_path))
    async with harness.start(ChatWorkflow, chat) as handle:
        await until(lambda: harness.asked)
        await until_a_person_is_asked(handle)
        assert len(harness.running()) == 1

        await handle.cancel()

        with pytest.raises(WorkflowFailureError) as raised:
            await handle.result()
    assert isinstance(raised.value.cause, CancelledError)

    history = await handle.fetch_history()
    assert (
        history.events[-1].event_type
        == EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED
    )
    stops = [
        event
        for event in history.events
        if event.activity_task_scheduled_event_attributes.activity_type.name
        == "claude-agent-sdk-close"
    ]
    assert len(stops) == 1
    assert harness.running() == []
    assert not notes(harness).exists()


async def reset(
    harness: Harness, handle: WorkflowHandle[Any, Any], task: int
) -> WorkflowHandle[Any, Any]:
    """Reset the Workflow to the end of its Workflow Task number ``task``, from 0, and return its new run."""
    finished = [
        event.event_id
        async for event in handle.fetch_history_events()
        if event.event_type == EventType.EVENT_TYPE_WORKFLOW_TASK_COMPLETED
    ]
    response = await harness.client.workflow_service.reset_workflow_execution(
        ResetWorkflowExecutionRequest(
            namespace=harness.client.namespace,
            workflow_execution=WorkflowExecution(workflow_id=handle.id),
            reason="test",
            workflow_task_finish_event_id=finished[task],
            request_id=str(uuid.uuid4()),
        )
    )
    return harness.client.get_workflow_handle(handle.id, run_id=response.run_id)


async def test_a_workflow_reset_to_its_start_runs_a_new_claude_code(
    harness: Harness,
) -> None:
    """Such as one reset while a person decides: the new run asks again."""
    harness.answers = ANSWERS
    chat = Chat(["write it"], str(harness.cli_path))
    async with harness.start(ChatWorkflow, chat) as handle:
        await until_a_person_is_asked(handle)

        new_run = await reset(harness, handle, 0)

        await until_a_person_is_asked(new_run)
    assert len(harness.cli_pids()) == 2


@pytest.mark.timeout(120)
async def test_a_workflow_reset_after_its_claude_code_closed_starts_a_new_one(
    harness: Harness,
) -> None:
    """Such as a finished chat reset to its first turn, whose Claude Code is gone: the new run repeats the turn."""
    harness.answers = {"hi": "Hello."}
    chat = Chat(["hi"], str(harness.cli_path), recover=True)
    async with harness.start(ChatWorkflow, chat) as handle:
        await handle.result()

        # The Workflow Task after the reservation, whose connection the new run reuses.
        new_run = await reset(harness, handle, 1)

        messages = await new_run.result()
    assert results(messages) == [["Hello."]]
    assert len(harness.cli_pids()) == 2


async def test_a_fork_continues_a_session_under_a_new_id_and_leaves_it_as_it_was(
    harness: Harness,
) -> None:
    conversations: dict[str, str] = {}

    def record(name: str, text: str) -> Callable[[dict[str, Any]], str]:
        def answer(request: dict[str, Any]) -> str:
            conversations[name] = json.dumps(request["messages"])
            return text

        return answer

    harness.answers = {
        "remember blue": "Remembered.",
        "which color": record("fork", "Blue."),
        "anything else": record("original", "No."),
    }
    async with harness.start(
        ForkingWorkflow, "remember blue", "which color", "anything else"
    ) as handle:
        original, fork, *ran_in = await handle.result()

    assert ran_in == [original, fork, original]
    # The fork has the original's history; the original never gets the fork's turn.
    assert "remember blue" in conversations["fork"]
    assert "remember blue" in conversations["original"]
    assert "which color" not in conversations["original"]


def decision(behavior: str, reason: str | None = None) -> dict[str, Any]:
    """A PreToolUse hook's output with a permission decision."""
    output = {"hookEventName": "PreToolUse", "permissionDecision": behavior}
    if reason is not None:
        output["permissionDecisionReason"] = reason
    return {"hookSpecificOutput": output}


async def test_a_hook_deny_refuses_the_call_without_asking(harness: Harness) -> None:
    hooks = [Hook("PreToolUse", decision("deny", "No writes"), matcher="Bash")]

    messages = await harness.run(ANSWERS, ["write it"], hooks=hooks)

    assert asked_about(messages) == []
    denied = "PreToolUse:Bash hook error: No writes"
    assert tool_results(messages) == [["toolu_1", denied, True]]
    assert not notes(harness).exists()
    [hook_input] = harness.hook_inputs
    assert hook_input["tool_use_id"] == "toolu_1"


async def test_a_hook_that_raised_has_no_opinion(harness: Harness) -> None:
    hook = Hook("PreToolUse", decision("deny", "No."), fail=True)

    messages = await harness.run(ANSWERS, ["write it"], hooks=[hook])

    # The call is asked about, as if there were no hook.
    assert asked_about(messages) == ["toolu_1"]
    assert notes(harness).exists()


async def test_a_hook_out_of_time_stops_the_call(harness: Harness) -> None:
    hook = Hook("PreToolUse", decision("allow"), wait=5, timeout=1)

    messages = await harness.run(ANSWERS, ["write it"], hooks=[hook])

    # As in Claude Code, the call does not run.
    assert asked_about(messages) == []
    [[_, text, is_error]] = tool_results(messages)
    assert is_error
    assert "did not respond before its timeout" in text
    assert not notes(harness).exists()


async def test_an_interrupt_while_a_hook_runs_ends_the_turn(harness: Harness) -> None:
    hooks = [Hook("PreToolUse", decision("allow"), wait=3600)]

    messages = await harness.run(
        WRITE_IT_AND_TWO,
        ["write it", "two"],
        interrupt_when=lambda: harness.hook_inputs,
        hooks=hooks,
    )

    assert results(messages) == [[None, "error_during_execution"], ["Two."]]
    assert not notes(harness).exists()
    assert len(harness.cli_pids()) == 1


async def test_an_sdk_mcp_tool_runs_once_in_the_workflow(harness: Harness) -> None:
    answers = {
        "echo it": tool_use("toolu_1", "mcp__app__echo", text="hi"),
        "tool_result:toolu_1": "Echoed.",
    }

    messages = await harness.run(answers, ["echo it"], sdk_tools=True)

    # It is asked about as Claude Code asks about an MCP tool.
    assert [m for m in messages if m[0] in ("Ask", "Echo")] == [
        ["Ask", "toolu_1"],
        ["Echo", "hi"],
    ]
    assert tool_results(messages) == [
        ["toolu_1", [{"type": "text", "text": "echo: hi"}], None]
    ]
    assert messages[-1] == ["Result", "Echoed."]
    assert harness.asked == ["echo it", "tool_result:toolu_1"]


async def test_an_mcp_server_turned_off_stays_off_after_losing_claude_code(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Claude Code 2.1.330 defers MCP tools behind tool search.
    monkeypatch.setenv("ENABLE_TOOL_SEARCH", "false")
    reached, release = threading.Event(), threading.Event()
    tools_seen: list[list[str]] = []

    def answer_after_the_crash(request: dict[str, Any]) -> str:
        tools_seen.append([tool["name"] for tool in request.get("tools", [])])
        if not reached.is_set():
            reached.set()
            release.wait(30)
        return "Hi."

    async def crash_during_the_call() -> None:
        await until(reached.is_set)
        harness.kill_processes()
        release.set()

    def answer_bye(request: dict[str, Any]) -> str:
        tools_seen.append([tool["name"] for tool in request.get("tools", [])])
        return "Bye."

    crash = asyncio.create_task(crash_during_the_call())
    messages = await harness.run(
        {"hello": answer_after_the_crash, "bye": answer_bye},
        ["hello", "bye"],
        recover=True,
        sdk_tools=True,
        disabled_mcp_servers=["app"],
    )
    await crash

    assert results(messages) == [["Hi."], ["Bye."]]
    assert len(tools_seen) == 3
    assert all("mcp__app__echo" not in tools for tools in tools_seen[:2])
    assert "mcp__app__echo" in tools_seen[2]


async def test_a_reconnect_keeps_the_structured_output_of_the_last_turn(
    harness: Harness,
) -> None:
    reached, release = threading.Event(), threading.Event()
    histories: list[str] = []

    def answer_after_the_crash(request: dict[str, Any]) -> str:
        histories.append(json.dumps(request["messages"]))
        if not reached.is_set():
            reached.set()
            release.wait(30)
        return "Bye."

    async def crash_during_the_call() -> None:
        await until(reached.is_set)
        harness.kill_processes()
        release.set()

    crash = asyncio.create_task(crash_during_the_call())
    await harness.run(
        {
            "hello": tool_use("toolu_1", "StructuredOutput", answer="hi"),
            "bye": answer_after_the_crash,
        },
        ["hello", "bye"],
        recover=True,
        output_format={
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    )
    await crash

    assert len(histories) == 2
    assert all("Tool result missing" not in history for history in histories)
    assert "Structured output provided successfully" in histories[1]


def background(command: str) -> dict[str, Any]:
    """Answers for "start it", which runs ``command`` in the background; its end wakes the agent."""
    return {
        # First: the harness answers with the first key the last user message
        # has, and the notification's text has the other keys too.
        "<task-notification>": "Finished.",
        "start it": tool_use(
            "toolu_1", "Bash", command=command, run_in_background=True
        ),
        "tool_result:toolu_1": "Started.",
    }


async def test_the_sdks_query_function_ends_once_claude_code_is_done(
    harness: Harness,
) -> None:
    """As without Temporal, a background task finishes first, and its end starts another turn."""
    harness.answers = background("sleep 2")
    async with harness.start(OneShotWorkflow, "start it", ["Bash"]) as handle:
        messages = await handle.result()

    assert results(messages) == [["Started."], ["Finished."]]
    # Ending the input stopped the CLI.
    assert harness.running() == []


async def test_a_turn_claude_code_starts_on_its_own_while_idle_is_watched(
    harness: Harness,
) -> None:
    """A background task's end starts a turn, whose tool call asks the Workflow."""
    answers = {
        **background("sleep 2"),
        "<task-notification>": bash("toolu_2", "echo hi > notes.txt"),
        "tool_result:toolu_2": "Finished.",
    }

    messages = await harness.run(answers, ["start it"], follow_ups=1)

    assert asked_about(messages) == ["toolu_2"]
    assert results(messages) == [["Started."], ["Finished."]]
    assert len(harness.cli_pids()) == 1


class PublishStreamEvents(ConnectionHooks):
    """Publishes each stream event to the Workflow Stream topic its query context names."""

    async def on_message(self, message: Output, query_context: Any) -> None:
        if message.get("type") != "stream_event" or query_context is None:
            return

        async with WorkflowStreamClient.from_within_activity() as stream:
            stream.topic(query_context).publish(message)


async def test_connection_hooks_publish_partial_messages_the_workflow_also_gets(
    harness: Harness,
) -> None:
    harness.answers = {"hi": "Hello."}
    harness.plugin = ClaudeAgentSDKPlugin(connection_hooks=PublishStreamEvents)
    async with harness.start(StreamingWorkflow, "hi") as handle:
        stream = WorkflowStreamClient.create(harness.client, handle.id)
        deltas: list[str] = []
        published = 0
        async for item in stream.subscribe("events", poll_cooldown=timedelta(0)):
            published += 1
            event = item.data["event"]
            if event["type"] == "content_block_delta":
                deltas.append(event["delta"]["text"])
            if event["type"] == "message_stop":
                break
        await handle.signal(StreamingWorkflow.finish)
        messages = await handle.result()

    assert deltas == ["Hello."]
    # The Workflow gets each StreamEvent too, along with the whole messages.
    assert messages.count(["StreamEvent"]) == published
    assert [m for m in messages if m != ["StreamEvent"]] == [
        ["AssistantMessage", ["Hello."]],
        ["Result", "Hello."],
    ]


class RecordResultContexts(ConnectionHooks):
    """Records the query context each turn's result arrives in."""

    seen: list[Any] = []

    async def on_message(self, message: Output, query_context: Any) -> None:
        if message.get("type") == "result":
            self.seen.append(query_context)


async def test_a_new_prompt_on_connect_drops_the_last_turns_query_context(
    harness: Harness,
) -> None:
    harness.answers = {"hello": "Hi.", "bye": "Bye."}
    harness.plugin = ClaudeAgentSDKPlugin(connection_hooks=RecordResultContexts)
    RecordResultContexts.seen = []

    async with harness.start(
        ReconnectingWorkflow, str(harness.cli_path), "hello", "bye"
    ) as handle:
        await handle.result()

    assert harness.asked == ["hello", "bye"]
    assert RecordResultContexts.seen == ["first", None]


async def test_cancelling_the_workflow_while_connect_sends_its_prompt_stops_claude_code(
    harness: Harness,
) -> None:
    async with harness.start(
        PromptOnConnectWorkflow, str(harness.cli_path), "hello"
    ) as handle:
        while not await handle.query(PromptOnConnectWorkflow.prompt_waiting):
            await asyncio.sleep(0.05)

        await handle.cancel()

        with pytest.raises(WorkflowFailureError):
            await handle.result()

        assert harness.running() == []
    assert harness.asked == []
