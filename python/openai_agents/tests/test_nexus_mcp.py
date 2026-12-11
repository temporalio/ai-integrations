"""Run an OpenAI agent with the shared Nexus MCP registration."""

import subprocess
import sys
from datetime import timedelta
from typing import Any
from uuid import uuid4

import nexusrpc.handler
import pytest
from agents import Agent, RunContextWrapper, Runner
from agents.items import ToolCallOutputItem
from agents.mcp.util import ToolFilterContext
from mcp import Client as MCPClient
from mcp.server.mcpserver import MCPServer as SDKMCPServer
from mcp.types import Tool

from temporalio import nexus, nexusmcp, workflow
from temporalio.client import Client
from temporalio.exceptions import ApplicationError
from temporalio.mcp import MCPPlugin, NexusService, TemporalMCPClient
from temporalio.openai_agents import ModelActivityParameters
from temporalio.openai_agents.testing import (
    AgentEnvironment,
    ResponseBuilders,
    TestModel,
)
from temporalio.openai_agents.workflow import temporal_mcp_server
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer
from tests.helpers import new_worker


@nexusrpc.service
@nexusmcp.service
class GreetingService:
    say_hello: nexusrpc.Operation[dict[str, str], str]
    hidden: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class GreetingWorkflow:
    @workflow.run
    async def run(self, input: dict[str, str]) -> str:
        return f"Hello {input['name']}"


@nexusrpc.handler.service_handler(service=GreetingService)
@nexusmcp.service_handler
class GreetingHandler:
    def __init__(self) -> None:
        self.calls = 0

    @nexusmcp.tool(description="Greet someone")
    @nexus.workflow_run_operation
    async def say_hello(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        self.calls += 1
        return await ctx.start_workflow(
            GreetingWorkflow.run, input, id=f"greet-{ctx.request_id}"
        )

    @nexusmcp.tool(description="A tool excluded by the workflow filter")
    @nexusrpc.handler.sync_operation
    async def hidden(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise AssertionError("the hidden tool must not be called")


@workflow.defn
class NexusAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        def tool_filter(context: ToolFilterContext, tool: Tool) -> bool:
            return context.server_name == "hello" and tool.name == "say_hello"

        server = temporal_mcp_server(
            "hello", tool_filter=tool_filter, require_approval="always"
        )
        agent = Agent[None](name="Greeter", mcp_servers=[server])
        tools = await server.list_tools(RunContextWrapper(None), agent)
        assert [tool.name for tool in tools] == ["say_hello"]
        result = await Runner.run(agent, "Say hello to Tom")
        assert len(result.interruptions) == 1
        # Approval stays in the SDK's workflow-side run state. Resuming executes
        # the same MCP tool through Nexus, with no additional tool Activity.
        state = result.to_state()
        state.approve(result.interruptions[0])
        result = await Runner.run(agent, state)
        outputs = [
            item.output
            for item in result.new_items
            if isinstance(item, ToolCallOutputItem)
        ]
        assert len(outputs) == 1
        assert "Hello Tom" in str(outputs[0])
        return result.final_output


@pytest.mark.parametrize("registration", ["openai", "mcp"])
async def test_nexus_mcp_filter_approval_async_result_and_replay(
    client: Client, env: WorkflowEnvironment, registration: str
) -> None:
    endpoint = f"greetings-{uuid4()}"
    destination = NexusService(service="GreetingService", endpoint=endpoint)
    handler = GreetingHandler()
    async with AgentEnvironment(
        model=TestModel.returning_responses(
            [
                ResponseBuilders.tool_call(
                    '{"name":"Tom"}', "say_hello", call_id="call-1", item_id="item-1"
                ),
                ResponseBuilders.output_message("Hello Tom!"),
            ]
        ),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=10)
        ),
        mcp_servers={"hello": destination} if registration == "openai" else None,
    ) as environment:
        client = environment.applied_on_client(client)
        plugins = [MCPPlugin({"hello": destination})] if registration == "mcp" else []
        async with new_worker(
            client,
            NexusAgentWorkflow,
            GreetingWorkflow,
            plugins=plugins,
            nexus_service_handlers=[handler],
        ) as worker:
            await env.create_nexus_endpoint(endpoint, worker.task_queue)
            handle = await client.start_workflow(
                NexusAgentWorkflow.run,
                id=f"nexus-agent-{uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            assert await handle.result() == "Hello Tom!"
            history = await handle.fetch_history()

        assert handler.calls == 1
        assert [
            event.nexus_operation_scheduled_event_attributes.operation
            for event in history.events
            if event.HasField("nexus_operation_scheduled_event_attributes")
        ] == ["list_tools", "say_hello"]
        activities = [
            event.activity_task_scheduled_event_attributes.activity_type.name
            for event in history.events
            if event.HasField("activity_task_scheduled_event_attributes")
        ]
        assert len(activities) == 2  # Only the model calls use Activities.
        assert not any(name.startswith("temporalio.mcp.") for name in activities)
        await Replayer(
            workflows=[NexusAgentWorkflow],
            plugins=[environment.openai_agents_plugin, *plugins],
        ).replay_workflow(history)
        assert handler.calls == 1


@workflow.defn
class SplitRegistrationWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        tools = await TemporalMCPClient("weather").list_tools()
        try:
            # An empty name fails in the Nexus client before any operation is
            # scheduled, so this checks the Nexus route without an endpoint.
            await TemporalMCPClient("hello").call_tool("")
        except ApplicationError as error:
            return [tool.name for tool in tools.tools] + [error.type or ""]
        raise AssertionError("the Nexus route was not registered")


async def test_mcp_plugin_supplies_activities_when_openai_plugin_does_not(
    client: Client,
) -> None:
    def unused_factory() -> Any:
        raise AssertionError("the OpenAI plugin must not run its factory")

    weather = SDKMCPServer("weather")

    @weather.tool()
    def forecast() -> str:  # pyright: ignore[reportUnusedFunction]
        return "sunny"

    async with AgentEnvironment(
        model=TestModel.returning_responses([]),
        register_activities=False,
        mcp_servers={
            "weather": unused_factory,
            "hello": NexusService(service="GreetingService", endpoint="unused"),
        },
    ) as environment:
        client = environment.applied_on_client(client)
        async with new_worker(
            client,
            SplitRegistrationWorkflow,
            plugins=[MCPPlugin({"weather": lambda: MCPClient(weather)})],
        ) as worker:
            result = await client.execute_workflow(
                SplitRegistrationWorkflow.run,
                id=f"split-registration-{uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
    assert result == ["forecast", "MCPError"]


@pytest.mark.parametrize("block_mcp", [False, True])
def test_constructor_annotations_resolve(block_mcp: bool) -> None:
    # A new interpreter, so blocking temporalio.mcp does not affect other tests.
    code = (
        "import sys, typing\n"
        + ("sys.modules['temporalio.mcp'] = None\n" if block_mcp else "")
        + "import inspect\n"
        + "from temporalio.openai_agents import OpenAIAgentsPlugin\n"
        + "from temporalio.openai_agents.testing import AgentEnvironment\n"
        + "typing.get_type_hints(AgentEnvironment.__init__)\n"
        + "inspect.get_annotations(OpenAIAgentsPlugin.__init__, eval_str=True)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
