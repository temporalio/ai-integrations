"""The Activities a :class:`TemporalTransport` runs, which reach Claude Code through a :class:`Connector`."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from typing import Any

from claude_agent_sdk import CLIConnectionError, ProcessError, Transport
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

from temporalio import activity
from temporalio.claude_agent_sdk._constants import (
    CLOSE,
    CONNECT,
    END_INPUT,
    READ,
    RESERVE_PRIVATE_TASK_QUEUE,
    WRITE,
)
from temporalio.claude_agent_sdk._heartbeat_decorator import (
    auto_heartbeater,
)
from temporalio.claude_agent_sdk._types import (
    ConnectActivityInput,
    ConnectionHooks,
    Connector,
    ReadActivityInput,
    WriteActivityInput,
)
from temporalio.exceptions import ApplicationError

logger = logging.getLogger(__name__)

# How long a failed write waits for Claude Code to exit: a closed stdin
# doesn't mean the process has ended.
_EXIT_WAIT_SECONDS = 5.0


class TemporalTransportActivities:
    """Route transport Activities to the private Worker Entity's connections."""

    def __init__(
        self,
        connector: Connector,
        private_task_queue: str,
        max_connections: int,
        connection_hooks: type[ConnectionHooks],
    ) -> None:
        """Route Activities to connections started with ``connector``."""
        self.private_task_queue = private_task_queue
        self.max_connections = max_connections
        self._connector = connector
        self._reserve_lock = asyncio.Lock()
        self._connections: dict[str, _ClaudeCodeConnection] = {}
        self._connection_hooks = connection_hooks

    @activity.defn(name=RESERVE_PRIVATE_TASK_QUEUE)
    @auto_heartbeater
    async def reserve_private_task_queue(self, connection_id: str) -> str:
        """Reserve a connection slot and return its private task queue."""
        async with self._reserve_lock:
            if connection_id in self._connections:
                return self.private_task_queue

            if len(self._connections) >= self.max_connections:
                raise ApplicationError(
                    f"This private Worker Entity already runs its limit of {self.max_connections} Claude Code connections.",
                    non_retryable=True,
                )

            self._connections[connection_id] = _ClaudeCodeConnection(
                self._connector, self._connection_hooks()
            )
            return self.private_task_queue

    @activity.defn(name=CONNECT)
    @auto_heartbeater
    async def connect(self, connection_id: str, request: ConnectActivityInput) -> None:
        """Start Claude Code for the reserved connection."""
        await self._get_connection(connection_id).connect(request)

    @activity.defn(name=WRITE)
    @auto_heartbeater
    async def write(self, connection_id: str, request: WriteActivityInput) -> None:
        """Write to Claude Code's stdin."""
        await self._get_connection(connection_id).write(request)

    @activity.defn(name=END_INPUT)
    @auto_heartbeater
    async def end_input(self, connection_id: str) -> None:
        """Close Claude Code's stdin."""
        await self._get_connection(connection_id).end_input()

    @activity.defn(name=READ)
    @auto_heartbeater
    async def read(self, connection_id: str, request: ReadActivityInput) -> None:
        """Signal each message from Claude Code to the Workflow."""
        await self._get_connection(connection_id).read(request)

    @activity.defn(name=CLOSE)
    @auto_heartbeater
    async def close(self, connection_id: str) -> None:
        """Close Claude Code and release its slot."""
        connection = self._connections.get(connection_id)
        if connection is None:
            return

        await connection.close()
        self._connections.pop(connection_id, None)

    async def close_all(self) -> None:
        """Close every connection, logging each failure."""
        results = await asyncio.gather(
            *(self.close(connection_id) for connection_id in self._connections),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                # Log rather than raise, so the Worker's own error isn't hidden.
                logger.error(
                    "Failed to close a Claude Code connection.", exc_info=result
                )

    def _get_connection(self, connection_id: str) -> _ClaudeCodeConnection:
        connection = self._connections.get(connection_id)
        if connection is None:
            raise ApplicationError("Claude Code connection is not reserved.")
        return connection


class _ClaudeCodeConnection:
    """The process for one reserved connection."""

    def __init__(self, connector: Connector, connection_hooks: ConnectionHooks) -> None:
        self._connector = connector
        self._connection_hooks = connection_hooks
        self._close_lock = asyncio.Lock()
        self._transport: Transport | None = None
        self._query_context: Any = None
        self._input_ended = False
        self._closing = False

    async def connect(self, request: ConnectActivityInput) -> None:
        """Start Claude Code for the reservation."""
        if self._transport is None:
            self._transport = await self._connector.connect(request)

    async def write(self, request: WriteActivityInput) -> None:
        """Write to Claude Code's stdin."""
        transport = self._running_transport()
        self._query_context = request.query_context
        try:
            await transport.write(request.text)
        except CLIConnectionError as error:
            # Writing can see Claude Code's exit before reading does.
            if not self._input_ended and _is_own_failure(await _exit_code(transport)):
                raise _non_retryable(error) from error
            raise

    async def end_input(self) -> None:
        """Close Claude Code's stdin."""
        transport = self._running_transport()
        self._input_ended = True
        await transport.end_input()

    async def read(self, request: ReadActivityInput) -> None:
        """Signal each message from Claude Code to the Workflow, and fail if Claude Code exits while its input is still open."""
        info = activity.info()
        if info.workflow_id is None:
            raise ApplicationError(
                "The read Activity must be started by a Workflow.", non_retryable=True
            )

        handle = activity.client().get_workflow_handle(
            info.workflow_id, run_id=info.workflow_run_id
        )

        transport = self._running_transport()

        try:
            async for message in _failing_on_own_exit(transport.read_messages()):
                # TODO: Remove the shield once https://github.com/temporalio/sdk-python/pull/2214 is released.
                await asyncio.shield(
                    self._connection_hooks.on_message(message, self._query_context)
                )
                await handle.signal(request.signal_name, [message])
        except Exception:
            if self._closing:
                return

            raise

        if self._input_ended or self._closing:
            return

        raise ApplicationError("Claude Code's output ended.")

    async def close(self) -> None:
        """Close the process if it has started."""
        async with self._close_lock:
            if self._transport is not None:
                self._closing = True
                await self._transport.close()
                self._transport = None

    def _running_transport(self) -> Transport:
        if self._transport is None:
            raise ApplicationError(
                "No Claude Code connection established.", non_retryable=True
            )
        return self._transport


async def _exit_code(transport: Transport) -> int | None:
    """Claude Code's exit code, if the SDK's own subprocess transport runs it and it exits soon.

    Any other transport keeps its errors as they are: its exit status, if it has
    one, isn't something this plugin can read.
    """
    # On Windows no exit code counts (see _is_own_failure), so don't wait for one.
    if sys.platform == "win32" or not isinstance(transport, SubprocessCLITransport):
        return None

    process = transport._process
    if process is None:
        return None

    try:
        return await asyncio.wait_for(process.wait(), _EXIT_WAIT_SECONDS)
    except asyncio.TimeoutError:
        return None


async def _failing_on_own_exit(
    messages: AsyncIterator[dict[str, Any]],
) -> AsyncIterator[dict[str, Any]]:
    """Pass on the transport's messages, and fail without retries if Claude Code exits on its own.

    Only the transport's own ProcessError says how Claude Code exited, not one
    raised while a message is handled, such as by a hook.
    """
    try:
        async for message in messages:
            yield message
    except ProcessError as error:
        if _is_own_failure(error.exit_code):
            raise _non_retryable(error) from error
        raise


def _non_retryable(error: Exception) -> ApplicationError:
    """Claude Code's own failure, which a new connection would repeat."""
    return ApplicationError(str(error), type="ProcessError", non_retryable=True)


def _is_own_failure(exit_code: int | None) -> bool:
    """Whether Claude Code exited with its own failure, which a new connection would repeat.

    An exit code below 128 is Claude Code's own, such as a flag it rejects or a
    session it can't resume. A signal, from a crash or a kill, stays retryable:
    a negative code, or 128 plus the signal when Claude Code catches it (143 for
    SIGTERM). Windows has no such split: ``TerminateProcess`` exits with 1, so
    there every exit stays retryable.
    """
    if exit_code is None or sys.platform == "win32":
        return False

    return 0 < exit_code < 128
