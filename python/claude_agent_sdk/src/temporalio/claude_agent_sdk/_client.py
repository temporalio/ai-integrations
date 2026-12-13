"""A ``ClaudeSDKClient`` that survives losing Claude Code."""

import dataclasses
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any, Self

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    Message,
    PermissionMode,
    ResultMessage,
    UserMessage,
)

from temporalio.claude_agent_sdk._constants import (
    MAX_RECONNECTS_PER_TURN,
    MAX_WORKER_CONNECT_ATTEMPTS,
)
from temporalio.claude_agent_sdk._transport import TemporalTransport, _should_raise
from temporalio.exceptions import ActivityError, ApplicationError


class TemporalClaudeSDKClient(ClaudeSDKClient):
    """A ``ClaudeSDKClient`` that reconnects and repeats the turn when Claude Code is lost."""

    def __init__(
        self,
        options: ClaudeAgentOptions | None = None,
        **transport_kwargs: Any,
    ) -> None:
        """Create the client. Claude Code starts on ``connect()``.

        Args:
            options: Claude Agent SDK options.
            **transport_kwargs: Passed to :class:`TemporalTransport`.
        """
        options = options if options is not None else ClaudeAgentOptions()

        if "no-session-persistence" in options.extra_args:
            raise ApplicationError(
                "no-session-persistence is not supported: recovery resumes from the session's transcript."
            )

        self._session_id = options.resume
        self._reply_id = options.resume_session_at
        self._prompt: str | None = None
        self._disabled_mcp_servers: dict[str, None] = {}
        self._reconnects = 0  # Within the turn in progress

        self._temporal_transport = TemporalTransport(options, **transport_kwargs)
        super().__init__(options, transport=self._temporal_transport)

    async def __aenter__(self) -> Self:
        """Start Claude Code, and return this client so ``query_context`` type-checks."""
        await self.connect()
        return self

    async def connect(
        self, prompt: str | AsyncIterable[dict[str, Any]] | None = None
    ) -> None:
        """Start Claude Code after the last finished turn, retrying if it fails to start."""
        if prompt is not None and not isinstance(prompt, str):
            raise ApplicationError(
                "Streamed prompts are not currently supported. Pass the prompt as a string."
            )

        if isinstance(prompt, str):
            self._prompt = prompt

        # Resume after the last finished turn, or start a new session if none finished.
        self.options = dataclasses.replace(
            self.options, resume=self._session_id, resume_session_at=self._reply_id
        )
        self._temporal_transport.set_options(self.options)

        # Catch Worker errors that occur after Transport.connect, such as during the SDK's initialize handshake.
        for attempt in range(MAX_WORKER_CONNECT_ATTEMPTS):
            try:
                await super().connect()

                for server in self._disabled_mcp_servers:
                    await super().toggle_mcp_server(server, False)

                if prompt is not None:
                    await super().query(prompt)

                return
            except ActivityError as error:
                await self.disconnect()

                if attempt == MAX_WORKER_CONNECT_ATTEMPTS - 1 or _should_raise(error):
                    raise
            except BaseException:
                await self.disconnect()
                raise

    async def query(
        self,
        prompt: str | AsyncIterable[dict[str, Any]],
        session_id: str = "default",
        *,
        query_context: Any = None,
    ) -> None:
        """Send a prompt, reconnecting and sending it again if Claude Code is lost."""
        if not isinstance(prompt, str):
            raise ApplicationError(
                "Streamed prompts are not currently supported. Pass the prompt as a string."
            )

        self._prompt = prompt  # Sent again if Claude Code is lost before the result
        self._temporal_transport.set_query_context(query_context)

        while True:
            try:
                await super().query(prompt, session_id)
                return
            except ActivityError as error:
                if _should_raise(error) or not self._may_reconnect():
                    raise

                await self.disconnect()
                await self.connect()

    async def set_permission_mode(self, mode: PermissionMode) -> None:
        """Change the permission mode, and start Claude Code with it if it is lost."""
        await super().set_permission_mode(mode)
        self.options = dataclasses.replace(self.options, permission_mode=mode)

    async def set_model(self, model: str | None = None) -> None:
        """Change the model, and start Claude Code with it if it is lost."""
        await super().set_model(model)
        self.options = dataclasses.replace(self.options, model=model)

    async def toggle_mcp_server(self, server_name: str, enabled: bool) -> None:
        """Turn an MCP server on or off, and keep it that way if Claude Code is lost."""
        await super().toggle_mcp_server(server_name, enabled)

        if enabled:
            self._disabled_mcp_servers.pop(server_name, None)
        else:
            self._disabled_mcp_servers[server_name] = None

    async def receive_messages(self) -> AsyncIterator[Message]:
        """Yield Claude Code's messages, reconnecting and repeating the turn if Claude Code is lost."""
        reply_id = None  # The latest top-level transcript entry of the turn in progress
        while True:
            try:
                async for message in super().receive_messages():
                    if (
                        isinstance(message, (AssistantMessage, UserMessage))
                        and message.parent_tool_use_id is None
                    ):
                        reply_id = message.uuid
                    elif isinstance(message, ResultMessage):
                        self._session_id = message.session_id
                        self._reply_id = reply_id or self._reply_id

                        # The session now exists, so a reconnect only resumes it. Clear the flags
                        # that start a new session, fork one, continue the latest one, or guard the
                        # first resume.
                        self.options = dataclasses.replace(
                            self.options,
                            session_id=None,
                            fork_session=False,
                            continue_conversation=False,
                            resume_drops_turn=None,
                        )

                        self._prompt = None
                        self._temporal_transport.set_query_context(None)
                        reply_id = None
                        self._reconnects = 0
                        await self._temporal_transport.after_turn()
                    yield message
                return
            except ActivityError as error:
                if _should_raise(error) or not self._may_reconnect():
                    raise

                await self.disconnect()
                await self.connect(self._prompt)
                reply_id = None

    def _may_reconnect(self) -> bool:
        """Count a reconnect, unless this turn has used them all; a failure that keeps coming back then reaches the caller."""
        if self._reconnects >= MAX_RECONNECTS_PER_TURN:
            return False
        self._reconnects += 1
        return True
