"""The default connector: Claude Code in a subprocess of the Worker, run by the Claude Agent SDK's own transport."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from claude_agent_sdk import (
    ClaudeAgentOptions,
    CLIConnectionError,
    ProcessError,
    Transport,
)
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

from temporalio.claude_agent_sdk._types import ConnectActivityInput
from temporalio.exceptions import ApplicationError


class _ClaudeCodeTransport(SubprocessCLITransport):
    """Fails for good when Claude Code exits with its own error, such as a rejected flag, instead of starting it again."""

    async def write(self, data: str) -> None:
        try:
            await super().write(data)
        except CLIConnectionError as error:
            # Writing can see the exit before reading does.
            _raise_own_exit(error, self._process.returncode if self._process else None)
            raise

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        try:
            async for message in super().read_messages():
                yield message
        except ProcessError as error:
            _raise_own_exit(error, error.exit_code)
            raise


def _raise_own_exit(error: Exception, exit_code: int | None) -> None:
    # A crash or a kill exits with a negative code, or 128 plus the signal when Claude Code catches it.
    if exit_code is not None and 0 < exit_code < 128:
        raise ApplicationError(
            f"Claude Code exited with code {exit_code}: {error}",
            type=type(error).__name__,
            non_retryable=True,
        ) from error


class SubprocessConnector:
    """Run Claude Code in a subprocess of the Worker, as the Claude Agent SDK's ``SubprocessCLITransport`` does."""

    def __init__(self, *, stderr: Callable[[str], None] | None = None) -> None:
        """Optionally log Claude Code's stderr output on the Worker."""
        self._stderr = stderr  # https://code.claude.com/docs/en/agent-sdk/troubleshooting#processerror-command-failed-with-exit-code

    async def connect(self, request: ConnectActivityInput) -> Transport:
        """Start Claude Code."""
        options = ClaudeAgentOptions(
            cli_path=request.cli_path,
            cwd=request.cwd,
            env=request.env,
            user=request.user,
            max_buffer_size=request.max_buffer_size,
            stderr=self._stderr,
        )
        transport = _ClaudeCodeTransport(prompt="", options=options)
        # Run the command line the Workflow built, in place of one built from these options.
        transport._build_command = lambda: [str(transport._cli_path), *request.args]  # type: ignore[method-assign]

        await transport.connect()
        return transport
