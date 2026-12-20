"""The plugin's Activities, run as ActivityEnvironment runs them, with a shell script as the CLI."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from claude_agent_sdk import (
    CLIConnectionError,
    CLINotFoundError,
    ProcessError,
    Transport,
)

from temporalio.claude_agent_sdk import (
    ConnectActivityInput,
    ConnectionHooks,
    SubprocessConnector,
)
from temporalio.claude_agent_sdk._activities import TemporalTransportActivities
from temporalio.claude_agent_sdk._types import ReadActivityInput, WriteActivityInput
from temporalio.client import Client
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment
from tests.helpers.harness import CLAUDE, LocalCli
from tests.helpers.workflows import until

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not CLAUDE.is_file(),
    reason="needs sh and the Claude Agent SDK's bundled Claude Code",
)

# The task queue only this process polls.
PRIVATE_QUEUE = "claude-agent-sdk-private"


@pytest.fixture
def cli(tmp_path: Path) -> LocalCli:
    return LocalCli(tmp_path)


def activities(
    connector: Any = None, max_connections: int = 1
) -> TemporalTransportActivities:
    return TemporalTransportActivities(
        connector or SubprocessConnector(),
        PRIVATE_QUEUE,
        max_connections,
        ConnectionHooks,
    )


def request(cli: LocalCli, script: str) -> ConnectActivityInput:
    """The input to start a CLI that runs ``script``."""
    cli.set_cli(script)
    return ConnectActivityInput([], {}, cli_path=str(cli.cli_path))


async def test_a_reservation_returns_the_private_task_queue_up_to_the_limit() -> None:
    run = ActivityEnvironment().run
    reserving = activities()

    assert await run(reserving.reserve_private_task_queue, "a") == PRIVATE_QUEUE
    # A retried reservation takes no other slot.
    assert await run(reserving.reserve_private_task_queue, "a") == PRIVATE_QUEUE
    with pytest.raises(ApplicationError) as full:
        await run(reserving.reserve_private_task_queue, "b")
    assert full.value.non_retryable


async def test_closing_a_connection_frees_its_slot(cli: LocalCli) -> None:
    run = ActivityEnvironment().run
    reserving = activities()
    await run(reserving.reserve_private_task_queue, "a")
    await run(reserving.connect, "a", request(cli, "exec cat"))

    await run(reserving.close, "a")

    assert await run(reserving.reserve_private_task_queue, "b") == PRIVATE_QUEUE


async def test_a_connection_runs_one_claude_code_until_it_closes(
    cli: LocalCli,
) -> None:
    run = ActivityEnvironment().run
    connection = activities()
    stdin = cli.root / "stdin"
    launch = request(cli, f'exec cat > "{stdin}"')
    await run(connection.reserve_private_task_queue, "a")

    await run(connection.connect, "a", launch)
    # A retried connect starts nothing more.
    await run(connection.connect, "a", launch)
    await run(connection.write, "a", WriteActivityInput('{"n": 1}\n'))
    await run(connection.end_input, "a")
    await run(connection.close, "a")
    # A retried close, such as after its result was lost, does nothing.
    await run(connection.close, "a")

    assert stdin.read_text() == '{"n": 1}\n'
    assert len(cli.cli_pids()) == 1
    assert cli.running() == []


async def test_closing_a_connection_ends_its_read(cli: LocalCli) -> None:
    run = ActivityEnvironment(client=create_autospec(Client, instance=True)).run
    connection = activities()
    await run(connection.reserve_private_task_queue, "a")
    await run(connection.connect, "a", request(cli, "exec cat > /dev/null"))
    read = asyncio.ensure_future(run(connection.read, "a", ReadActivityInput("read")))
    await asyncio.sleep(0.5)

    await run(connection.close, "a")

    await read


async def test_closing_a_connection_ends_its_read_when_claude_code_must_be_stopped(
    cli: LocalCli,
) -> None:
    run = ActivityEnvironment(client=create_autospec(Client, instance=True)).run
    connection = activities()
    await run(connection.reserve_private_task_queue, "a")
    await run(connection.connect, "a", request(cli, "exec sleep 60"))
    read = asyncio.ensure_future(run(connection.read, "a", ReadActivityInput("read")))
    await asyncio.sleep(0.5)

    await run(connection.close, "a")

    await read


async def test_an_activity_for_a_connection_not_reserved_can_be_retried() -> None:
    with pytest.raises(ApplicationError) as raised:
        await ActivityEnvironment().run(activities().end_input, "missing")

    assert not raised.value.non_retryable


async def test_closing_every_connection_logs_each_that_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Such as a remote connector whose close call fails, on a Worker shutting down."""
    closed: list[str] = []

    class Process:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self) -> None:
            if self.name == "fails":
                raise OSError("close failed")
            closed.append(self.name)

    class Connector:
        async def connect(self, request: ConnectActivityInput) -> Any:
            return Process(request.args[0])

    run = ActivityEnvironment().run
    connections = activities(Connector(), max_connections=2)
    for name in ("fails", "closes"):
        await run(connections.reserve_private_task_queue, name)
        await run(connections.connect, name, ConnectActivityInput([name], {}, None))

    await connections.close_all()

    assert closed == ["closes"]
    assert "Failed to close a Claude Code connection" in caplog.text


@pytest.mark.parametrize(
    ("launch", "error", "reason"),
    [
        (
            ConnectActivityInput([], {}, None, cwd="/missing"),
            CLIConnectionError,
            "Working directory",
        ),
        (
            ConnectActivityInput([], {}, cli_path="/missing/claude"),
            CLINotFoundError,
            "/missing/claude",
        ),
    ],
)
async def test_a_connect_that_cannot_start_claude_code_raises_why(
    launch: ConnectActivityInput, error: type[Exception], reason: str
) -> None:
    run = ActivityEnvironment().run
    connection = activities()
    await run(connection.reserve_private_task_queue, "a")

    with pytest.raises(error, match=reason):
        await run(connection.connect, "a", launch)


async def write(transport: Transport) -> None:
    await transport.write('{"n": 1}\n')


async def read(transport: Transport) -> None:
    async for _ in transport.read_messages():
        pass


async def exited(cli: LocalCli, script: str) -> Transport:
    """The default connector's transport, once its CLI ran ``script`` and exited."""
    transport: Any = await SubprocessConnector().connect(request(cli, script))
    await transport._process.wait()
    return transport


@pytest.mark.parametrize("use", [write, read])
async def test_claude_codes_own_exit_is_not_retried(cli: LocalCli, use: Any) -> None:
    transport = await exited(cli, "exit 1")

    with pytest.raises(ApplicationError, match="exited with code 1") as raised:
        await use(transport)

    assert raised.value.non_retryable


@pytest.mark.parametrize("use", [write, read])
@pytest.mark.parametrize("script", ["kill -KILL $$", "exit 143"])
async def test_a_killed_claude_code_can_be_retried(
    cli: LocalCli, use: Any, script: str
) -> None:
    transport = await exited(cli, script)

    with pytest.raises((CLIConnectionError, ProcessError)):
        await use(transport)


async def test_a_write_to_a_closed_stdin_can_be_retried_at_once(cli: LocalCli) -> None:
    """Claude Code that still runs has no exit code, and the write doesn't wait for one."""
    closed = cli.root / "closed"
    transport = await SubprocessConnector().connect(
        request(cli, f'exec 0<&-; touch "{closed}"; exec sleep 30')
    )
    await until(closed.exists)

    with pytest.raises(CLIConnectionError):
        await asyncio.wait_for(write(transport), 5)

    assert cli.running()
    await transport.close()
