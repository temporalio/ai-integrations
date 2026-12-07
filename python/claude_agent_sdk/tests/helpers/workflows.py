"""The Workflows the tests chat through, and how they describe what the Claude Agent SDK gets."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import claude_agent_sdk as sdk
from claude_agent_sdk.types import HookEvent

from temporalio import workflow
from temporalio.claude_agent_sdk import (
    ClaudeAgentSDKPlugin,
    TemporalClaudeSDKClient,
    TemporalTransport,
)
from temporalio.client import Client, WorkflowHandle
from temporalio.contrib.workflow_streams import WorkflowStream
from temporalio.exceptions import ActivityError
from temporalio.worker import Interceptor, Replayer, Worker


@dataclasses.dataclass
class Hook:
    """A Claude Agent SDK hook a ChatWorkflow registers: one matcher with one callback.

    The callback records its input, waits ``wait`` seconds, then returns ``output``,
    or raises with ``fail``.
    """

    event: HookEvent
    output: dict[str, Any] = dataclasses.field(default_factory=dict[str, Any])
    matcher: str | None = None
    wait: float = 0
    fail: bool = False
    timeout: float | None = None


@dataclasses.dataclass
class Chat:
    """The prompts a ChatWorkflow sends, and the options it sends them with."""

    prompts: list[str]
    cli_path: str | None = None
    """The CLI to run on the Worker, or ``None`` for the bundled one."""
    allowed_tools: list[str] = dataclasses.field(default_factory=list[str])
    deny_interrupt: bool = False
    """Deny with ``interrupt=True``."""
    tools: list[str] | None = None
    hooks: list[Hook] = dataclasses.field(default_factory=list[Hook])
    sdk_tools: bool = False
    """Serve ``mcp__app__echo`` from a Claude Agent SDK MCP server in the Workflow."""
    follow_ups: int = 0
    """How many turns more to read after the prompts', which Claude Code starts on its own."""
    close_after: float = 0
    """Seconds to wait after the last turn before closing, so the next read is running."""
    recover: bool = False
    session_id: str | None = None
    disabled_mcp_servers: list[str] = dataclasses.field(default_factory=list[str])
    output_format: dict[str, Any] | None = None
    """Chat through a :class:`TemporalClaudeSDKClient`, which repeats a turn Claude Code was lost in."""


@workflow.defn
class ChatWorkflow:
    """Sends each prompt, asks a person about each tool call, and describes it all."""

    @workflow.init
    def __init__(self, chat: Chat) -> None:
        self.messages: list[Any] = []
        self.pending: list[str] = []
        self.decisions: dict[str, bool] = {}
        self.chat = chat
        self.client: sdk.ClaudeSDKClient | None = None
        self.hook_inputs: list[dict[str, Any]] = []

    @workflow.run
    async def run(self, chat: Chat) -> list[Any]:
        hooks: dict[HookEvent, list[sdk.HookMatcher]] = {}
        for hook in chat.hooks:
            matcher = sdk.HookMatcher(hook.matcher, [self.callback(hook)], hook.timeout)
            hooks.setdefault(hook.event, []).append(matcher)
        options = sdk.ClaudeAgentOptions(
            cli_path=chat.cli_path,
            can_use_tool=self.approve,
            permission_mode="default",
            allowed_tools=chat.allowed_tools,
            tools=chat.tools,
            hooks=hooks,
            mcp_servers={"app": self.app_server()} if chat.sdk_tools else {},
            session_id=chat.session_id,
            output_format=chat.output_format,
        )
        if chat.recover:
            client: sdk.ClaudeSDKClient = TemporalClaudeSDKClient(options)
        else:
            client = sdk.ClaudeSDKClient(options, transport=TemporalTransport(options))
        async with client:
            self.client = client
            for server in chat.disabled_mcp_servers:
                await client.toggle_mcp_server(server, False)
            for index, prompt in enumerate(chat.prompts):
                if index and index == len(chat.prompts) - 1:
                    for server in chat.disabled_mcp_servers:
                        await client.toggle_mcp_server(server, True)
                await client.query(prompt)
                await self.receive(client)
            for _ in range(chat.follow_ups):
                await self.receive(client)
            if chat.close_after:
                await workflow.sleep(chat.close_after)
        return self.messages

    async def receive(self, client: sdk.ClaudeSDKClient) -> None:
        async for message in client.receive_response():
            if not isinstance(message, sdk.SystemMessage):
                self.messages.append(describe(message))

    async def approve(
        self, _tool: str, _input: dict[str, Any], context: sdk.ToolPermissionContext
    ) -> sdk.PermissionResult:
        tool_use_id = context.tool_use_id or ""
        self.messages.append(["Ask", tool_use_id])
        self.pending.append(tool_use_id)
        try:
            await workflow.wait_condition(lambda: tool_use_id in self.decisions)
        except asyncio.CancelledError:
            self.messages.append(["Cancelled", tool_use_id])
            raise
        finally:
            self.pending.remove(tool_use_id)
        if not self.decisions[tool_use_id]:
            return sdk.PermissionResultDeny(
                message="A person denied it", interrupt=self.chat.deny_interrupt
            )
        return sdk.PermissionResultAllow()

    def app_server(self) -> sdk.McpSdkServerConfig:
        """A Claude Agent SDK MCP server whose ``echo`` tool records each call."""

        @sdk.tool("echo", "Echo the text back", {"text": str})
        async def echo(args: dict[str, Any]) -> dict[str, Any]:
            self.messages.append(["Echo", args["text"]])
            return {"content": [{"type": "text", "text": f"echo: {args['text']}"}]}

        return sdk.create_sdk_mcp_server("app", tools=[echo])

    def callback(self, hook: Hook) -> sdk.HookCallback:
        async def callback(
            hook_input: Any, tool_use_id: str | None, _context: sdk.HookContext
        ) -> Any:
            self.hook_inputs.append(hook_input)
            self.messages.append(["Hook", hook_input["hook_event_name"], tool_use_id])
            if hook.wait:
                await workflow.sleep(hook.wait)
            if hook.fail:
                raise RuntimeError("The hook failed")
            return hook.output

        return callback

    @workflow.query
    def hooks_run(self) -> list[dict[str, Any]]:
        """Each hook callback's input, in the order they ran."""
        return self.hook_inputs

    @workflow.update
    async def interrupt(self) -> None:
        assert self.client is not None
        await self.client.interrupt()

    @workflow.update
    def decide(self, tool_use_id: str, allow: bool) -> None:
        self.decisions[tool_use_id] = allow

    @workflow.query
    def pending_approvals(self) -> list[str]:
        return self.pending


@workflow.defn
class OneShotWorkflow:
    """Sends the prompt with the Claude Agent SDK's ``query`` function, which ends the input after it."""

    @workflow.run
    async def run(
        self, prompt: str, allowed_tools: list[str] | None = None
    ) -> list[Any]:
        options = sdk.ClaudeAgentOptions(
            permission_mode="default", allowed_tools=allowed_tools or []
        )
        messages: list[Any] = []
        transport = TemporalTransport(options)
        async for message in sdk.query(
            prompt=prompt, options=options, transport=transport
        ):
            if not isinstance(message, sdk.SystemMessage):
                messages.append(describe(message))
        return messages


@workflow.defn
class StreamingWorkflow:
    """Sends the prompt with ``include_partial_messages``, with the ``events`` topic as its query context. Returns the messages, stream events included, once told to ``finish``."""

    @workflow.init
    def __init__(self, prompt: str) -> None:
        del prompt
        self.stream = WorkflowStream()
        self.finished = False

    @workflow.run
    async def run(self, prompt: str) -> list[Any]:
        options = sdk.ClaudeAgentOptions(include_partial_messages=True)
        messages: list[Any] = []
        async with TemporalClaudeSDKClient(options) as client:
            await client.query(prompt, query_context="events")
            async for message in client.receive_response():
                if not isinstance(message, sdk.SystemMessage):
                    messages.append(describe(message))
        # Subscribers read the stream only while the Workflow runs.
        await workflow.wait_condition(lambda: self.finished)
        return messages

    @workflow.signal
    def finish(self) -> None:
        self.finished = True


@workflow.defn
class ReconnectingWorkflow:
    """Asks ``first`` with a query context, then disconnects and connects again with ``second`` as the prompt."""

    @workflow.run
    async def run(self, cli_path: str, first: str, second: str) -> None:
        async with TemporalClaudeSDKClient(
            sdk.ClaudeAgentOptions(cli_path=cli_path)
        ) as client:
            await client.query(first, query_context="first")
            async for _ in client.receive_response():
                pass

            await client.disconnect()
            await client.connect(second)
            async for _ in client.receive_response():
                pass


@workflow.defn
class PromptOnConnectWorkflow:
    """Connects with ``prompt``, whose write waits in a ``before_write`` hook until the Workflow is cancelled."""

    def __init__(self) -> None:
        self.writes = 0

    @workflow.run
    async def run(self, cli_path: str, prompt: str) -> None:
        async def before_write(task_queue: str) -> None:
            del task_queue
            self.writes += 1
            if self.writes == 2:
                await workflow.wait_condition(lambda: False)

        client = TemporalClaudeSDKClient(
            sdk.ClaudeAgentOptions(cli_path=cli_path),
            hooks={"before_write": before_write},
        )
        await client.connect(prompt)

    @workflow.query
    def prompt_waiting(self) -> bool:
        return self.writes == 2


@workflow.defn
class ForkingWorkflow:
    """Asks in a new session, then in a fork of it, then in the original again."""

    @workflow.run
    async def run(self, first: str, in_fork: str, in_original: str) -> list[str]:
        """The session IDs the Workflow chose, then the one each turn ran in."""
        original = str(workflow.uuid4())
        fork = str(workflow.uuid4())
        turns = [
            (first, sdk.ClaudeAgentOptions(session_id=original)),
            (
                in_fork,
                sdk.ClaudeAgentOptions(
                    resume=original, fork_session=True, session_id=fork
                ),
            ),
            (in_original, sdk.ClaudeAgentOptions(resume=original)),
        ]
        ran_in: list[str] = []
        for prompt, options in turns:
            transport = TemporalTransport(options)
            async with sdk.ClaudeSDKClient(options, transport=transport) as client:
                await client.query(prompt)
                async for message in client.receive_response():
                    if isinstance(message, sdk.ResultMessage):
                        ran_in.append(message.session_id)
        return [original, fork, *ran_in]


@workflow.defn
class CliRunWorkflow:
    """Runs the CLI at ``cli_path`` until its output ends.

    With ``settings``, a JSON string, the sandbox is enabled too.
    """

    @workflow.run
    async def run(self, cli_path: str, settings: str | None = None) -> None:
        options = sdk.ClaudeAgentOptions(
            cli_path=cli_path,
            settings=settings,
            sandbox={"enabled": True} if settings else None,
        )
        transport = TemporalTransport(options)
        await transport.connect()
        await transport.end_input()
        try:
            async for _ in transport.read_messages():
                pass
        except ActivityError:
            pass
        await transport.close()


def describe(message: sdk.Message) -> list[Any]:
    """The message's type and the fields of each content block."""
    if isinstance(message, sdk.ResultMessage):
        if message.is_error:
            return ["Result", message.result, message.subtype]
        return ["Result", message.result]
    blocks = getattr(message, "content", [])
    return [type(message).__name__, *[list(dataclasses.astuple(b)) for b in blocks]]


def tool_use(id: str, name: str, **tool_input: Any) -> dict[str, Any]:
    """An answer that calls the tool ``name`` with ``tool_input``."""
    return {"type": "tool_use", "id": id, "name": name, "input": tool_input}


def bash(id: str, command: str) -> dict[str, Any]:
    """An answer that asks to run ``command``."""
    return tool_use(id, "Bash", command=command)


async def until(condition: Callable[[], object], timeout: float = 30) -> None:
    """Wait until ``condition`` holds, and fail if it does not within ``timeout`` seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        if loop.time() > deadline:
            raise TimeoutError(f"Waited {timeout} seconds for {condition}")
        await asyncio.sleep(0.05)


@contextlib.asynccontextmanager
async def start_workflow(
    client: Client,
    workflow_type: type,
    *args: Any,
    interceptors: Sequence[Interceptor] = (),
    plugin: ClaudeAgentSDKPlugin | None = None,
) -> AsyncIterator[WorkflowHandle[Any, Any]]:
    """Start ``workflow_type`` on a Worker of its own, with ``plugin`` or a default one.

    Once the block ends, replays the Workflow's history, which fails if it
    is not deterministic.
    """
    task_queue = str(uuid.uuid4())
    plugin = plugin or ClaudeAgentSDKPlugin()
    async with Worker(
        client,
        task_queue=task_queue,
        workflows=[workflow_type],
        plugins=[plugin],
        interceptors=interceptors,
    ):
        handle = await client.start_workflow(
            workflow_type.__name__, args=args, id=task_queue, task_queue=task_queue
        )
        yield handle
    replayer = Replayer(workflows=[workflow_type], plugins=[plugin])
    await replayer.replay_workflow(await handle.fetch_history())
