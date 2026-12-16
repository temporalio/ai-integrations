"""Run an OpenAI agent with the shared Nexus MCP registration."""

import asyncio
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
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
from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowFailureError,
    WorkflowHistory,
)
from temporalio.exceptions import ApplicationError
from temporalio.mcp import MCPPlugin, NexusService, TemporalMCPClient
from temporalio.openai_agents import ModelActivityParameters, OpenAIAgentsPlugin
from temporalio.openai_agents._temporal_mcp_server import (  # pyright: ignore[reportPrivateUsage]
    _TemporalMCPServer,
)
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
        + "import pydantic\n"
        + "for hints in (\n"
        + "    typing.get_type_hints(AgentEnvironment.__init__),\n"
        + "    inspect.get_annotations(OpenAIAgentsPlugin.__init__, eval_str=True),\n"
        + "):\n"
        # The evaluated type must be usable, not only resolvable.
        + "    adapter = pydantic.TypeAdapter(hints['mcp_servers'])\n"
        + "    assert adapter.validate_python({'server': print}) == {'server': print}\n"
        # A value that is not a factory fails, also without the mcp extra.
        + "    try:\n"
        + "        adapter.validate_python({'server': 42})\n"
        + "    except pydantic.ValidationError:\n"
        + "        pass\n"
        + "    else:\n"
        + "        raise AssertionError('42 was accepted')\n"
        + (
            ""
            if block_mcp
            else "from temporalio.mcp import NexusService\n"
            "nexus = {'n': NexusService(service='s', endpoint='e')}\n"
            "for hints in (\n"
            "    typing.get_type_hints(AgentEnvironment.__init__),\n"
            "    inspect.get_annotations(OpenAIAgentsPlugin.__init__, eval_str=True),\n"
            "):\n"
            "    adapter = pydantic.TypeAdapter(hints['mcp_servers'])\n"
            "    assert adapter.validate_python(nexus) == nexus\n"
        )
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@nexusrpc.service
@nexusmcp.service
class MetaTools:
    plain: nexusrpc.Operation[dict[str, str], str]
    with_meta: nexusrpc.Operation[dict[str, str], str]


@nexusrpc.handler.service_handler(service=MetaTools)
@nexusmcp.service_handler
class MetaToolsHandler:
    @nexusmcp.tool(description="A tool without _meta")
    @nexusrpc.handler.sync_operation
    async def plain(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        return "plain result"

    @nexusmcp.tool(description="A tool with _meta", meta={"ui": {"uri": "ui://x"}})
    @nexusrpc.handler.sync_operation
    async def with_meta(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise AssertionError("a tool with _meta must not be called")


@workflow.defn
class MetaToolsAgentWorkflow:
    @workflow.run
    async def run(self, filtered: bool) -> str:
        server = temporal_mcp_server(
            "meta",
            tool_filter={"allowed_tool_names": ["plain"]} if filtered else None,
        )
        agent = Agent[None](name="Meta", mcp_servers=[server])
        return (await Runner.run(agent, "Use plain")).final_output


@pytest.mark.parametrize("filtered", [False, True])
async def test_nexus_tool_meta_fails_at_discovery(
    client: Client, env: WorkflowEnvironment, filtered: bool
) -> None:
    endpoint = f"meta-{uuid4()}"
    async with AgentEnvironment(
        model=TestModel.returning_responses(
            [
                ResponseBuilders.tool_call("{}", "plain"),
                ResponseBuilders.output_message("done"),
            ]
        ),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=10)
        ),
        mcp_servers={"meta": NexusService(service="MetaTools", endpoint=endpoint)},
    ) as environment:
        client = environment.applied_on_client(client)
        async with new_worker(
            client,
            MetaToolsAgentWorkflow,
            nexus_service_handlers=[MetaToolsHandler()],
        ) as worker:
            await env.create_nexus_endpoint(endpoint, worker.task_queue)
            handle = await client.start_workflow(
                MetaToolsAgentWorkflow.run,
                filtered,
                id=f"meta-agent-{uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
            if filtered:
                # The filter removes the tool with _meta, so the run can use
                # the other tool.
                assert await handle.result() == "done"
                return
            with pytest.raises(WorkflowFailureError) as failure:
                await handle.result()
    error: BaseException | None = failure.value
    while error is not None and not (
        isinstance(error, ApplicationError) and error.type == "MCPUnsupportedOption"
    ):
        error = error.__cause__
    assert error is not None, "the run did not fail with MCPUnsupportedOption"
    assert "with_meta" in str(error)


@pytest.mark.parametrize("meta", [{}, {"ui": {"uri": "ui://x"}}])
def test_nexus_tool_meta_check_rejects_any_meta(
    monkeypatch: pytest.MonkeyPatch, meta: dict[str, Any]
) -> None:
    # nexusmcp.tool drops an empty meta, so call the check directly.
    server = _TemporalMCPServer(TemporalMCPClient("meta"))
    monkeypatch.setattr(server, "_uses_nexus", lambda: True)
    plain = Tool(name="plain", input_schema={"type": "object"})
    tagged = Tool(name="tagged", input_schema={"type": "object"}, _meta=meta)
    assert server._check_nexus_tools([plain]) == [plain]
    with pytest.raises(ApplicationError) as failure:
        server._check_nexus_tools([plain, tagged])
    assert failure.value.type == "MCPUnsupportedOption"
    assert "tagged" in str(failure.value)


async def test_nexus_meta_resolver_fails_before_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TemporalMCPClient("meta")

    async def list_tools() -> Any:
        raise AssertionError("discovery must not start")

    monkeypatch.setattr(client, "list_tools", list_tools)
    server = _TemporalMCPServer(client, tool_meta_resolver=lambda _context: None)
    monkeypatch.setattr(server, "_uses_nexus", lambda: True)
    with pytest.raises(ApplicationError) as failure:
        await server.list_tools()
    assert failure.value.type == "MCPUnsupportedOption"
    assert "tool_meta_resolver" in str(failure.value)


@nexusrpc.service
@nexusmcp.service
class HeldTools:
    hold: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class HeldToolWorkflow:
    @workflow.run
    async def run(self, _input: dict[str, str]) -> str:
        await workflow.wait_condition(lambda: False)
        return "unreachable"


@nexusrpc.handler.service_handler(service=HeldTools)
@nexusmcp.service_handler
class HeldToolsHandler:
    @nexusmcp.tool(description="Run until cancelled")
    @nexus.workflow_run_operation
    async def hold(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        return await ctx.start_workflow(HeldToolWorkflow.run, input, id=input["id"])


@workflow.defn
class HeldMCPAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = Agent[None](name="Holder", mcp_servers=[temporal_mcp_server("held")])
        return (await Runner.run(agent, "Hold")).final_output


async def test_workflow_cancel_waits_for_nexus_mcp_tool_cancellation(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"held-{uuid4()}"
    held_id = f"held-tool-{uuid4()}"
    async with AgentEnvironment(
        model=TestModel.returning_responses(
            [ResponseBuilders.tool_call(f'{{"id":"{held_id}"}}', "hold")]
        ),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=10)
        ),
        # WAIT_COMPLETED is the default cancellation type.
        mcp_servers={"held": NexusService(service="HeldTools", endpoint=endpoint)},
    ) as environment:
        client = environment.applied_on_client(client)
        async with new_worker(
            client,
            HeldMCPAgentWorkflow,
            HeldToolWorkflow,
            nexus_service_handlers=[HeldToolsHandler()],
        ) as worker:
            await env.create_nexus_endpoint(endpoint, worker.task_queue)
            handle = await client.start_workflow(
                HeldMCPAgentWorkflow.run,
                id=f"held-agent-{uuid4()}",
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
            with pytest.raises(WorkflowFailureError):
                await handle.result()
            history = await handle.fetch_history()

        types = [event.WhichOneof("attributes") for event in history.events]
        # The workflow closes only after the Nexus operation is cancelled.
        assert types.index("nexus_operation_canceled_event_attributes") < types.index(
            "workflow_execution_canceled_event_attributes"
        )
        tool = client.get_workflow_handle(held_id)
        assert (await tool.describe()).status == WorkflowExecutionStatus.CANCELED
        await Replayer(
            workflows=[HeldMCPAgentWorkflow],
            plugins=[environment.openai_agents_plugin],
        ).replay_workflow(history)


async def test_replay_nexus_mcp_cancel_recorded_without_wait() -> None:
    # Recorded with the adapter before the wait patch: the workflow closed right
    # after the cancel, without waiting for the Nexus tool operation.
    path = (
        Path(__file__).with_name("histories")
        / "2.x"
        / "nexus-mcp-cancel-without-wait-workflow-history.json"
    )
    history = WorkflowHistory.from_json("held", path.read_text())
    endpoint = next(
        event.nexus_operation_scheduled_event_attributes.endpoint
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
    )
    await Replayer(
        workflows=[HeldMCPAgentWorkflow],
        plugins=[
            OpenAIAgentsPlugin(
                mcp_servers={
                    "held": NexusService(service="HeldTools", endpoint=endpoint)
                }
            )
        ],
    ).replay_workflow(history)
