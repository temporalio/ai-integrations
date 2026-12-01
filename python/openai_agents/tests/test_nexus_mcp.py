"""Run an OpenAI agent with the shared Nexus MCP registration."""

from datetime import timedelta
from uuid import uuid4

import pytest

from temporalio import workflow
from temporalio.openai_agents.workflow import temporal_mcp_server

with workflow.unsafe.imports_passed_through():
    import nexusrpc
    import nexusrpc.handler
    from agents import Agent, RunContextWrapper, Runner
    from agents.items import ToolCallOutputItem
    from agents.mcp.util import ToolFilterContext
    from mcp.types import Tool

    from temporalio import nexus, nexus_mcp
    from temporalio.client import Client
    from temporalio.mcp import MCPPlugin, NexusService
    from temporalio.openai_agents import ModelActivityParameters
    from temporalio.openai_agents.testing import (
        AgentEnvironment,
        ResponseBuilders,
        TestModel,
    )
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer
    from tests.helpers import new_worker


@nexusrpc.service
@nexus_mcp.service
class GreetingService:
    say_hello: nexusrpc.Operation[dict[str, str], str]
    hidden: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class GreetingWorkflow:
    @workflow.run
    async def run(self, input: dict[str, str]) -> str:
        return f"Hello {input['name']}"


@nexusrpc.handler.service_handler(service=GreetingService)
@nexus_mcp.service_handler
class GreetingHandler:
    def __init__(self) -> None:
        self.calls = 0

    @nexus_mcp.tool(description="Greet someone")
    @nexus.workflow_run_operation
    async def say_hello(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        self.calls += 1
        return await ctx.start_workflow(
            GreetingWorkflow.run, input, id=f"greet-{ctx.request_id}"
        )

    @nexus_mcp.tool(description="A tool excluded by the workflow filter")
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
