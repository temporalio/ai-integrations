"""TemporalTransport in a Workflow, with a shell script as the CLI."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import json
import sys
import uuid
from pathlib import Path
from typing import Any, cast

import pytest
from claude_agent_sdk import ClaudeAgentOptions, CLIConnectionError, CLINotFoundError

from temporalio import workflow
from temporalio.claude_agent_sdk import (
    ClaudeAgentSDKPlugin,
    ClaudeCodeProcess,
    ConnectActivityInput,
    SubprocessConnector,
    TemporalTransport,
)
from temporalio.claude_agent_sdk._constants import CONNECTION_LOST
from temporalio.claude_agent_sdk._errors import activity_error
from temporalio.claude_agent_sdk._types import Connection
from temporalio.client import Client, WorkflowFailureError
from temporalio.contrib.workflow_streams import WorkflowTopicHandle
from temporalio.exceptions import ActivityError, ApplicationError, RetryState
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker
from tests.helpers.harness import CLAUDE, LocalCli
from tests.helpers.workflows import start_workflow

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not CLAUDE.is_file(),
    reason="needs sh and the Claude Agent SDK's bundled Claude Code",
)

RESULT = {"type": "result"}


@workflow.defn
class TransportWorkflow:
    """Writes ``lines`` to the CLI at ``cli_path``, and reads what reaches the Claude Agent SDK up to a result."""

    @workflow.run
    async def run(
        self,
        cli_path: str,
        lines: list[dict[str, Any]],
        max_buffer_size: int | None = None,
        connect_queue: str | None = None,
    ) -> list[Any]:
        options = ClaudeAgentOptions(cli_path=cli_path, max_buffer_size=max_buffer_size)
        # None runs the launch on the Workflow's task queue, as by default. Set
        # for every Activity, as a user might, it moves only the launch.
        queue: workflow.ActivityConfig = {"task_queue": connect_queue}
        transport = TemporalTransport(
            options,
            activity_options={
                "connect": queue,
                "write": queue,
                "end_input": queue,
                "read": queue,
                "close": queue,
            },
        )
        await transport.connect()
        for line in lines:
            await transport.write(json.dumps(line) + "\n")
        messages: list[Any] = []
        async for message in transport.read_messages():
            messages.append(message)
            if message["type"] == "result":
                break
        await transport.close()
        return messages


@pytest.fixture
def cli(tmp_path: Path) -> LocalCli:
    return LocalCli(tmp_path)


async def run_transport(
    env: WorkflowEnvironment,
    cli: LocalCli,
    script: str,
    lines: list[Any],
    max_buffer_size: int | None = None,
) -> list[Any]:
    """Run a TransportWorkflow whose CLI runs ``script``, and return what reached the Claude Agent SDK."""
    cli.set_cli(script)
    async with start_workflow(
        env.client, TransportWorkflow, str(cli.cli_path), lines, max_buffer_size
    ) as handle:
        return await handle.result()


def test_the_cli_gets_the_options_env() -> None:
    options = ClaudeAgentOptions(
        enable_file_checkpointing=True, env={"MY_SETTING": "kept"}
    )

    env = TemporalTransport(options)._connect_input().env

    assert env["MY_SETTING"] == "kept"
    # As the Claude Agent SDK's own transport sets it for enable_file_checkpointing.
    assert env["CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"] == "true"


@pytest.mark.skipif(
    "client_app" not in ClaudeAgentOptions.__dataclass_fields__,
    reason="this Claude Agent SDK has no client_app option",
)
def test_the_cli_gets_the_client_app_over_the_options_env() -> None:
    options = cast(Any, ClaudeAgentOptions)(
        client_app="example/1.0", env={"CLAUDE_AGENT_SDK_CLIENT_APP": "other/2.0"}
    )

    env = TemporalTransport(options)._connect_input().env

    # As in the Claude Agent SDK, the option wins over options.env.
    assert env["CLAUDE_AGENT_SDK_CLIENT_APP"] == "example/1.0"


def test_a_session_store_is_rejected() -> None:
    from claude_agent_sdk import InMemorySessionStore

    with pytest.raises(ValueError, match="session_store"):
        TemporalTransport(ClaudeAgentOptions(session_store=InMemorySessionStore()))


def test_without_a_stream_the_workflow_gets_the_stream_events() -> None:
    event = {"type": "stream_event", "event": {"type": "message_start"}}
    transport = TemporalTransport(ClaudeAgentOptions(include_partial_messages=True))

    assert list(transport._handle_output([event, RESULT])) == [event, RESULT]  # pyright: ignore[reportPrivateUsage]


def test_with_a_stream_the_stream_events_go_to_it_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    published: list[Any] = []
    topic = WorkflowTopicHandle[Any](cast(Any, None), "partial", cast(Any, Any))
    monkeypatch.setattr(topic, "publish", published.append)
    event = {"type": "stream_event", "event": {"type": "message_start"}}
    transport = TemporalTransport(
        ClaudeAgentOptions(include_partial_messages=True), stream=topic
    )

    assert list(transport._handle_output([event, RESULT])) == [event, RESULT]  # pyright: ignore[reportPrivateUsage]
    assert published == [event]


def test_settings_are_json_not_a_file_path() -> None:
    options = ClaudeAgentOptions(settings="settings.json")
    with pytest.raises(ValueError, match="JSON object"):
        TemporalTransport(options)


async def test_once_the_connection_is_lost_no_activity_runs() -> None:
    """Only that Worker polls its task queue, so an Activity would wait out its timeout."""
    transport = TemporalTransport(ClaudeAgentOptions())
    transport._connection = Connection("handle", "gone-queue")  # pyright: ignore[reportPrivateUsage]
    gone = ActivityError(
        "Activity failed",
        scheduled_event_id=1,
        started_event_id=2,
        identity="worker",
        activity_type="claude-agent-sdk-read",
        activity_id="1",
        retry_state=RetryState.NON_RETRYABLE_FAILURE,
    )
    gone.__cause__ = activity_error(CLIConnectionError(CONNECTION_LOST))

    raised = transport._sdk_error(gone)  # pyright: ignore[reportPrivateUsage]

    assert isinstance(raised, CLIConnectionError)
    # Outside a Workflow, an Activity would raise.
    with pytest.raises(CLIConnectionError) as failed:
        await transport.write('{"type": "control_response"}\n')
    assert str(failed.value) == CONNECTION_LOST
    await transport.close()
    assert not transport.is_ready()


async def test_the_sdks_requests_go_under_ids_the_workflow_picks(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """The Claude Agent SDK's IDs are random, so a replayed Workflow would send different ones."""
    interrupt = {
        "type": "control_request",
        "request_id": "sdk_random",
        "request": {"subtype": "interrupt"},
    }
    sent = cli.root / "sent"
    # Answers the request it reads under the ID it was sent.
    answer = (
        f'read line; echo "$line" > "{sent}"; '
        """id=$(echo "$line" | sed 's/.*"request_id": "\\([^"]*\\)".*/\\1/'); """
        """echo '{"type": "control_response", "response": {"subtype": "success", "request_id": "'$id'"}}'; """
        f"echo '{json.dumps(RESULT)}'"
    )

    messages = await run_transport(env, cli, answer, [interrupt])

    assert json.loads(sent.read_text())["request_id"] != "sdk_random"
    assert messages[0]["response"]["request_id"] == "sdk_random"


async def test_a_response_to_no_sdk_request_reaches_the_sdk_as_it_is(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """Such as the SDK's own answer to a tool permission, which replay-user-messages echoes."""
    echoed = {
        "type": "control_response",
        "response": {"subtype": "success", "request_id": "cli_1"},
    }
    script = f"echo '{json.dumps(echoed)}'; echo '{json.dumps(RESULT)}'"

    messages = await run_transport(env, cli, script, [])

    assert messages == [echoed, RESULT]


async def test_after_the_launch_the_activities_run_on_the_workers_connector_queue(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """Only the Worker that started the subprocess can reach it."""
    cli.set_cli("exec cat")
    async with start_workflow(
        env.client, TransportWorkflow, str(cli.cli_path), [RESULT]
    ) as handle:
        assert await handle.result() == [RESULT]

    queues: dict[str, str] = {}
    async for event in handle.fetch_history_events():
        scheduled = event.activity_task_scheduled_event_attributes
        if scheduled.activity_type.name:
            queues[scheduled.activity_type.name] = scheduled.task_queue.name
    shared = queues.pop("claude-agent-sdk-connect")
    assert set(queues) == {
        "claude-agent-sdk-write",
        "claude-agent-sdk-read",
        "claude-agent-sdk-close",
    }
    [connector_queue] = set(queues.values())
    assert connector_queue != shared
    assert connector_queue.startswith("claude-agent-sdk-")


async def test_claude_code_can_run_on_workers_of_its_own(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """The launch goes to their task queue, as the README shows. The other Activities follow it there, whatever queue they're given."""

    class NoClaudeCode:
        async def connect(self, request: ConnectActivityInput) -> ClaudeCodeProcess:
            del request
            raise CLINotFoundError("Claude Code runs on the other Workers")

    cli.set_cli("exec cat")
    claude_queue, task_queue = str(uuid.uuid4()), str(uuid.uuid4())
    async with (
        Worker(env.client, task_queue=claude_queue, plugins=[ClaudeAgentSDKPlugin()]),
        Worker(
            env.client,
            task_queue=task_queue,
            workflows=[TransportWorkflow],
            plugins=[ClaudeAgentSDKPlugin(connector=NoClaudeCode())],
        ),
    ):
        result = await env.client.execute_workflow(
            TransportWorkflow.run,
            args=[str(cli.cli_path), [RESULT], None, claude_queue],
            id=task_queue,
            task_queue=task_queue,
        )

    assert result == [RESULT]


async def test_the_plugin_can_be_registered_on_the_client(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """The Worker for the plugin's connector queue gets the plugin from the Client too."""
    cli.set_cli("exec cat")
    config = env.client.config()
    config["plugins"] = [ClaudeAgentSDKPlugin()]
    client = Client(**config)
    task_queue = str(uuid.uuid4())
    async with Worker(client, task_queue=task_queue, workflows=[TransportWorkflow]):
        result = await client.execute_workflow(
            TransportWorkflow.run,
            args=[str(cli.cli_path), [RESULT]],
            id=task_queue,
            task_queue=task_queue,
        )

    assert result == [RESULT]


async def test_a_worker_stopping_leaves_other_workers_claude_code_running(
    env: WorkflowEnvironment, cli: LocalCli, tmp_path: Path
) -> None:
    """Such as two Workers that get the plugin from one Client."""
    ready, go = tmp_path / "ready", tmp_path / "go"
    cli.set_cli(
        f'touch "{ready}"; while [ ! -e "{go}" ]; do sleep 0.1; done; '
        f"echo '{json.dumps(RESULT)}'"
    )
    config = env.client.config()
    config["plugins"] = [ClaudeAgentSDKPlugin()]
    client = Client(**config)
    task_queue = str(uuid.uuid4())
    async with Worker(client, task_queue=task_queue, workflows=[TransportWorkflow]):
        handle = await client.start_workflow(
            TransportWorkflow.run,
            args=[str(cli.cli_path), []],
            id=task_queue,
            task_queue=task_queue,
        )
        while not ready.exists():
            await asyncio.sleep(0.05)

        async with Worker(client, task_queue=str(uuid.uuid4())):
            pass
        go.touch()

        assert await handle.result() == [RESULT]


@workflow.defn
class ClosesAgainWorkflow:
    """Cancels a close while its Activity runs, then closes again, as cleanup would."""

    @workflow.run
    async def run(self, cli_path: str) -> None:
        transport = TemporalTransport(ClaudeAgentOptions(cli_path=cli_path))
        await transport.connect()
        closing = asyncio.create_task(transport.close())
        await workflow.sleep(1)
        closing.cancel()
        with contextlib.suppress(ActivityError):
            await closing
        await transport.close()


async def test_a_cancelled_close_runs_again(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """Such as a Workflow cancelled while Claude Code closes, whose cleanup closes again."""
    closes: list[str] = []

    class HangsOnFirstClose:
        async def connect(self, request: ConnectActivityInput) -> ClaudeCodeProcess:
            process = await SubprocessConnector().connect(request)
            close = process.close

            async def close_once_it_is_not_the_first() -> None:
                closes.append("close")
                if len(closes) == 1:
                    await asyncio.Event().wait()
                await close()

            process.close = close_once_it_is_not_the_first  # type: ignore[method-assign]
            return process

    cli.set_cli("exec cat")
    task_queue = str(uuid.uuid4())
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[ClosesAgainWorkflow],
        plugins=[ClaudeAgentSDKPlugin(connector=HangsOnFirstClose())],
    ):
        await env.client.execute_workflow(
            ClosesAgainWorkflow.run,
            str(cli.cli_path),
            id=task_queue,
            task_queue=task_queue,
        )
        # Before the Worker's shutdown would stop it anyway.
        assert closes == ["close", "close"]
        assert cli.running() == []


async def test_a_line_that_is_not_a_json_object_is_skipped(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    """As the Claude Agent SDK skips it, such as ``[SandboxDebug] ...``."""
    script = f"echo '[SandboxDebug] x'; echo '{json.dumps(RESULT)}'"

    assert await run_transport(env, cli, script, []) == [RESULT]


async def test_a_line_over_max_buffer_size_fails_as_in_the_sdk(
    env: WorkflowEnvironment, cli: LocalCli
) -> None:
    script = f"echo '{json.dumps(RESULT)}'"

    with pytest.raises(WorkflowFailureError) as raised:
        await run_transport(env, cli, script, [], max_buffer_size=10)

    error = raised.value.cause
    assert isinstance(error, ApplicationError)
    assert error.type == "CLIJSONDecodeError"
    assert "maximum buffer size of 10 bytes" in error.message


def test_plugin_reports_package_version() -> None:
    assert ClaudeAgentSDKPlugin().version() == importlib.metadata.version(
        "temporalio-claude-agent-sdk"
    )
