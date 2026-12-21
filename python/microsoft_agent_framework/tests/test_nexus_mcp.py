"""MCP tools of a Nexus-backed MCP server through ``TemporalMCPToolProvider``."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any
from uuid import uuid4

import nexusrpc.handler
import pytest
from agent_framework import Agent, FunctionInvocationConfiguration
from mcp import Client as MCPClient

from temporalio import nexus, nexusmcp, workflow
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowFailureError
from temporalio.common import Priority, RetryPolicy
from temporalio.exceptions import ApplicationError, CancelledError
from temporalio.mcp import MCPPlugin, NexusService
from temporalio.microsoft_agent_framework import (
    MicrosoftAgentFrameworkPlugin,
    TemporalChatClient,
    TemporalMCPToolProvider,
)
from temporalio.microsoft_agent_framework.testing import (
    fake_chat_client,
    function_call_response,
    text_response,
)
from temporalio.worker import Replayer, Worker
from temporalio.workflow import ActivityCancellationType, VersioningIntent
from tests.helpers.microsoft_agent_framework import (
    INVOKE_MODEL,
    contents_summary,
    count_scheduled_activities,
    workflow_id,
)

# Constructing MCPServer imports rich, which reads random at import.
with workflow.unsafe.imports_passed_through():
    from tests.echo_mcp_server import server as echo_server


@workflow.defn
class GreetingWorkflow:
    @workflow.run
    async def run(self, input: dict[str, str]) -> str:
        return f"Hello {input['name']}"


@workflow.defn
class HeldToolWorkflow:
    @workflow.run
    async def run(self, _input: dict[str, str]) -> str:
        await workflow.wait_condition(lambda: False)
        return "unreachable"


@nexusrpc.service
@nexusmcp.service
class GreetingService:
    say_hello: nexusrpc.Operation[dict[str, str], str]
    forecast: nexusrpc.Operation[dict[str, str], dict[str, Any]]
    broken: nexusrpc.Operation[dict[str, str], str]
    hold: nexusrpc.Operation[dict[str, str], str]


@nexusrpc.handler.service_handler(service=GreetingService)
@nexusmcp.service_handler
class GreetingHandler:
    def __init__(self) -> None:
        self.calls: list[str] = []

    @nexusmcp.tool(description="Greet someone")
    @nexus.workflow_run_operation
    async def say_hello(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        self.calls.append("say_hello")
        return await ctx.start_workflow(
            GreetingWorkflow.run, input, id=f"greet-{ctx.request_id}"
        )

    @nexusmcp.tool(description="Get the forecast for a city")
    @nexusrpc.handler.sync_operation
    async def forecast(
        self, _ctx: nexusrpc.handler.StartOperationContext, input: dict[str, str]
    ) -> dict[str, Any]:
        self.calls.append("forecast")
        return {"city": input["city"], "sky": "sunny"}

    @nexusmcp.tool(description="Always fail")
    @nexusrpc.handler.sync_operation
    async def broken(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        self.calls.append("broken")
        raise nexusrpc.HandlerError(
            "disk full", type=nexusrpc.HandlerErrorType.BAD_REQUEST
        )

    @nexusmcp.tool(description="Run until cancelled")
    @nexus.workflow_run_operation
    async def hold(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        self.calls.append("hold")
        return await ctx.start_workflow(HeldToolWorkflow.run, input, id=input["id"])


@dataclass
class NexusInput:
    prompt: str = "greet Tom"
    servers: list[str] = field(default_factory=lambda: ["greetings"])
    activity_options: bool = False
    concurrent_tools: bool = True


@workflow.defn
class NexusMCPWorkflow:
    @workflow.run
    async def run(self, input: NexusInput) -> list[str]:
        options: dict[str, Any] = (
            {"start_to_close_timeout": timedelta(seconds=10)}
            if input.activity_options
            else {}
        )
        providers = [
            TemporalMCPToolProvider(name, tool_name_prefix=name, **options)
            for name in input.servers
        ]
        agent = Agent(
            client=TemporalChatClient(
                "model",
                function_invocation_configuration=FunctionInvocationConfiguration(
                    allow_concurrent_invocation=input.concurrent_tools,
                    include_detailed_errors=True,
                ),
            ),
            context_providers=providers,
        )
        return contents_summary(await agent.run(input.prompt))


def _plugin(
    script: list[Any], mcp_clients: dict[str, Any] | None
) -> tuple[MicrosoftAgentFrameworkPlugin, Any]:
    chat = fake_chat_client(script)
    return (
        MicrosoftAgentFrameworkPlugin(
            chat_clients={"model": chat}, mcp_clients=mcp_clients
        ),
        chat,
    )


def _worker(
    client: Client,
    plugin: MicrosoftAgentFrameworkPlugin,
    handler: GreetingHandler,
    plugins: list[Any] | None = None,
) -> Worker:
    return Worker(
        client,
        task_queue=f"nexus-mcp-{uuid4()}",
        workflows=[NexusMCPWorkflow, GreetingWorkflow, HeldToolWorkflow],
        nexus_service_handlers=[handler],
        plugins=[plugin, *(plugins or [])],
        max_cached_workflows=0,
    )


def _nexus_operations(history: Any) -> list[str]:
    return [
        event.nexus_operation_scheduled_event_attributes.operation
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
    ]


@pytest.mark.parametrize("registration", ["agent_framework", "mcp"])
async def test_nexus_tools_list_call_and_replay(
    client: Client, env: Any, registration: str
) -> None:
    endpoint = f"greetings-{uuid4()}"
    nexus_service = NexusService(service="GreetingService", endpoint=endpoint)
    plugin, chat = _plugin(
        [
            function_call_response(
                "greetings_say_hello", {"name": "Tom"}, call_id="call-1"
            ),
            function_call_response(
                "greetings_forecast", {"city": "Boston"}, call_id="call-2"
            ),
            text_response("Done."),
        ],
        {"greetings": nexus_service} if registration == "agent_framework" else None,
    )
    plugins = [MCPPlugin({"greetings": nexus_service})] if registration == "mcp" else []
    handler = GreetingHandler()
    async with _worker(client, plugin, handler, plugins) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusMCPWorkflow.run,
            NexusInput(),
            id=workflow_id("nexus-mcp"),
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        result = await handle.result()
        history = await handle.fetch_history()

    assert result == [
        "call:greetings_say_hello",
        "result:Hello Tom",
        "call:greetings_forecast",
        # A dict result is structured content, which the provider passes as JSON.
        'result:{"city": "Boston", "sky": "sunny"}',
        "text:Done.",
    ]
    tools = {t.name: t for t in chat().calls[0]["options"]["tools"]}
    assert set(tools) == {
        "greetings_say_hello",
        "greetings_forecast",
        "greetings_broken",
        "greetings_hold",
    }
    assert tools["greetings_say_hello"].description == "Greet someone"
    assert _nexus_operations(history) == ["list_tools", "say_hello", "forecast"]
    # Only the model calls run as Activities.
    assert await count_scheduled_activities(handle) == {INVOKE_MODEL: 3}
    await Replayer(
        workflows=[NexusMCPWorkflow], plugins=[plugin, *plugins]
    ).replay_workflow(history)
    assert handler.calls == ["say_hello", "forecast"]


async def test_nexus_and_activity_servers_in_one_plugin(
    client: Client, env: Any
) -> None:
    endpoint = f"greetings-{uuid4()}"
    plugin, _ = _plugin(
        [
            function_call_response("echo_echo", {"value": "ab"}, call_id="call-1"),
            function_call_response(
                "greetings_forecast", {"city": "Oslo"}, call_id="call-2"
            ),
            text_response("Done."),
        ],
        {
            "echo": lambda: MCPClient(echo_server),
            "greetings": NexusService(service="GreetingService", endpoint=endpoint),
        },
    )
    async with _worker(client, plugin, GreetingHandler()) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusMCPWorkflow.run,
            NexusInput(prompt="both", servers=["echo", "greetings"]),
            id=workflow_id("nexus-mcp-mixed"),
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        result = await handle.result()
        history = await handle.fetch_history()
    assert 'result:{"result": "ab"}' in result
    assert 'result:{"city": "Oslo", "sky": "sunny"}' in result
    assert _nexus_operations(history) == ["list_tools", "forecast"]
    assert await count_scheduled_activities(handle) == {
        INVOKE_MODEL: 3,
        "temporalio.mcp.echo.list-tools": 1,
        "temporalio.mcp.echo.call-tool": 1,
    }


async def test_nexus_failed_operation_is_tool_error(client: Client, env: Any) -> None:
    endpoint = f"greetings-{uuid4()}"
    plugin, _ = _plugin(
        [
            function_call_response("greetings_broken", {}, call_id="call-1"),
            text_response("The tool failed."),
        ],
        {"greetings": NexusService(service="GreetingService", endpoint=endpoint)},
    )
    async with _worker(client, plugin, GreetingHandler()) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        result = await client.execute_workflow(
            NexusMCPWorkflow.run,
            NexusInput(prompt="break"),
            id=workflow_id("nexus-mcp-error"),
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    # The failed operation is an is_error result, which the provider raises
    # as a tool error, as for an Activity-backed server.
    (tool_result,) = [c for c in result if c.startswith("result:")]
    assert tool_result.startswith("result:Error: Function failed.")
    assert "MCP tool returned an error: disk full" in tool_result
    assert result[-1] == "text:The tool failed."


async def test_nexus_rejects_activity_options(client: Client, env: Any) -> None:
    endpoint = f"greetings-{uuid4()}"
    handler = GreetingHandler()
    plugin, _ = _plugin(
        [text_response("unused")],
        {"greetings": NexusService(service="GreetingService", endpoint=endpoint)},
    )
    async with _worker(client, plugin, handler) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusMCPWorkflow.run,
            NexusInput(activity_options=True),
            id=workflow_id("nexus-mcp-options"),
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        with pytest.raises(WorkflowFailureError) as excinfo:
            await handle.result()
        history = await handle.fetch_history()
    cause = excinfo.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "MCPUnsupportedOption"
    assert cause.non_retryable
    assert "start_to_close_timeout" in cause.message
    # The run fails before any operation or model call.
    assert _nexus_operations(history) == []
    assert await count_scheduled_activities(handle) == {}


@pytest.mark.parametrize(
    ("option", "given"),
    [
        ({}, []),
        ({"task_queue": "q"}, ["task_queue"]),
        (
            {"schedule_to_close_timeout": timedelta(seconds=1)},
            ["schedule_to_close_timeout"],
        ),
        (
            {"schedule_to_start_timeout": timedelta(seconds=1)},
            ["schedule_to_start_timeout"],
        ),
        # None turns heartbeats off, so it is a choice too.
        ({"heartbeat_timeout": None}, ["heartbeat_timeout"]),
        # None is the default of the other options.
        ({"retry_policy": None}, []),
        ({"retry_policy": RetryPolicy()}, ["retry_policy"]),
        # A value equal to the default is still a choice the route cannot honor.
        (
            {"cancellation_type": ActivityCancellationType.TRY_CANCEL},
            ["cancellation_type"],
        ),
        ({"versioning_intent": VersioningIntent.DEFAULT}, ["versioning_intent"]),
        ({"summary": "s"}, ["summary"]),
        ({"priority": Priority.default}, ["priority"]),
    ],
)
def test_given_activity_options(option: dict[str, Any], given: list[str]) -> None:
    provider = TemporalMCPToolProvider("greetings", **option)
    assert provider._given_activity_options == given  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "concurrent_tools", [True, False], ids=["gather", "sequential"]
)
async def test_workflow_cancel_waits_for_nexus_tool_cancellation(
    client: Client, env: Any, concurrent_tools: bool
) -> None:
    endpoint = f"greetings-{uuid4()}"
    held_id = f"held-tool-{uuid4()}"
    plugin, _ = _plugin(
        [
            function_call_response("greetings_hold", {"id": held_id}, call_id="c1"),
            text_response("never reached"),
        ],
        # WAIT_COMPLETED is the default cancellation type.
        {"greetings": NexusService(service="GreetingService", endpoint=endpoint)},
    )
    async with _worker(client, plugin, GreetingHandler()) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusMCPWorkflow.run,
            NexusInput(prompt="hold", concurrent_tools=concurrent_tools),
            id=workflow_id("nexus-mcp-cancel"),
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        # Cancel only after the workflow task that processes the start
        # completes, so the cancel does not race the start.
        started = False
        async with asyncio.timeout(10):
            async for event in handle.fetch_history_events(wait_new_event=True):
                if event.HasField("nexus_operation_started_event_attributes"):
                    started = True
                elif started and event.HasField(
                    "workflow_task_completed_event_attributes"
                ):
                    break
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as excinfo:
            await handle.result()
        history = await handle.fetch_history()
    assert isinstance(excinfo.value.cause, CancelledError)
    types = [event.WhichOneof("attributes") for event in history.events]
    # The workflow closes only after the Nexus operation is cancelled, and the
    # model is not called again with the cancelled tool's result.
    assert types.index("nexus_operation_canceled_event_attributes") < types.index(
        "workflow_execution_canceled_event_attributes"
    )
    assert await count_scheduled_activities(handle) == {INVOKE_MODEL: 1}
    tool = client.get_workflow_handle(held_id)
    assert (await tool.describe()).status == WorkflowExecutionStatus.CANCELED
    await Replayer(workflows=[NexusMCPWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


@pytest.mark.parametrize("block_mcp", [False, True])
def test_constructor_annotations_resolve(block_mcp: bool) -> None:
    # A new interpreter, so blocking temporalio.mcp does not affect other tests.
    code = (
        "import sys, typing, inspect\n"
        + ("sys.modules['temporalio.mcp'] = None\n" if block_mcp else "")
        + "import pydantic\n"
        + "from temporalio.microsoft_agent_framework import MicrosoftAgentFrameworkPlugin\n"
        + "for hints in (\n"
        + "    typing.get_type_hints(MicrosoftAgentFrameworkPlugin.__init__),\n"
        + "    inspect.get_annotations(MicrosoftAgentFrameworkPlugin.__init__, eval_str=True),\n"
        + "):\n"
        # The evaluated type must be usable, not only resolvable.
        + "    adapter = pydantic.TypeAdapter(hints['mcp_clients'])\n"
        + "    assert adapter.validate_python({'s': print}) == {'s': print}\n"
        + "    try:\n"
        + "        adapter.validate_python({'s': 42})\n"
        + "    except pydantic.ValidationError:\n"
        + "        pass\n"
        + "    else:\n"
        + "        raise AssertionError('42 was accepted')\n"
        + (
            ""
            if block_mcp
            else "    from temporalio.mcp import NexusService\n"
            "    nexus = {'n': NexusService(service='s', endpoint='e')}\n"
            "    assert adapter.validate_python(nexus) == nexus\n"
        )
    )
    subprocess.run([sys.executable, "-c", code], check=True)
