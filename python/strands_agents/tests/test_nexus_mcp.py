"""Run a Strands agent with tools from a Nexus-backed MCP server."""

import asyncio
import subprocess
import sys
from datetime import timedelta
from typing import Any
from uuid import uuid4

import nexusrpc.handler
import pytest
from strands.hooks import AfterModelCallEvent
from strands.tools.executors import SequentialToolExecutor

from temporalio import nexus, nexusmcp, workflow
from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowFailureError,
    WorkflowHistory,
)
from temporalio.exceptions import ApplicationError
from temporalio.mcp import MCPPlugin, NexusService
from temporalio.strands_agents import StrandsPlugin, TemporalAgent, TemporalMCPClient
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from tests.common import get_activities
from tests.mock_model import MockModel


def _nexus_operations(history: WorkflowHistory) -> list[str]:
    return [
        event.nexus_operation_scheduled_event_attributes.operation
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
    ]


def _tool_results(agent: TemporalAgent) -> list[dict[str, Any]]:
    return [
        {
            "status": block["toolResult"]["status"],
            "text": [item.get("text") for item in block["toolResult"]["content"]],
        }
        for message in agent.messages
        for block in message["content"]
        if "toolResult" in block
    ]


def _application_error(error: BaseException | None) -> ApplicationError:
    while error is not None and not isinstance(error, ApplicationError):
        error = error.__cause__
    assert error is not None, "the run did not fail with an ApplicationError"
    return error


@nexusrpc.service
@nexusmcp.service
class GreetingService:
    say_hello: nexusrpc.Operation[dict[str, str], str]
    hidden: nexusrpc.Operation[dict[str, str], str]
    fail: nexusrpc.Operation[dict[str, str], str]
    echo: nexusrpc.Operation[dict[str, str], dict[str, str]]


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

    @nexusmcp.tool(description="Return a tool error")
    @nexusrpc.handler.sync_operation
    async def fail(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise ApplicationError("tool failed", non_retryable=True)

    @nexusmcp.tool(description="Echo the input")
    @nexusrpc.handler.sync_operation
    async def echo(
        self, _ctx: nexusrpc.handler.StartOperationContext, input: dict[str, str]
    ) -> dict[str, str]:
        return input


@workflow.defn
class NexusAgentWorkflow:
    @workflow.run
    async def run(self) -> list[dict[str, Any]]:
        hello = TemporalMCPClient(
            "hello",
            cache_tools=True,
            prefix="greet",
            tool_filters={"rejected": ["hidden"]},
        )
        agent = TemporalAgent(
            model="mock", start_to_close_timeout=timedelta(seconds=10), tools=[hello]
        )
        assert str(await agent.invoke_async("Say hello to Tom")) == "Done!\n"
        assert sorted(agent.tool_names) == [
            "greet_echo",
            "greet_fail",
            "greet_say_hello",
        ]
        return _tool_results(agent)


@pytest.mark.parametrize("registration", ["strands", "mcp"])
async def test_nexus_mcp_tools_results_and_replay(
    client: Client, env: WorkflowEnvironment, registration: str
) -> None:
    endpoint = f"greetings-{uuid4()}"
    destination = NexusService(service="GreetingService", endpoint=endpoint)
    handler = GreetingHandler()
    model = lambda: MockModel(  # noqa: E731
        [
            {"name": "greet_say_hello", "input": {"name": "Tom"}},
            {"name": "greet_fail", "input": {}},
            {"name": "greet_echo", "input": {"value": "x"}},
            "Done!",
        ]
    )
    if registration == "strands":
        plugins: list[Any] = [
            StrandsPlugin(models={"mock": model}, mcp_clients={"hello": destination})
        ]
    else:
        # A separate MCPPlugin registers the name; StrandsPlugin has no MCP.
        plugins = [
            StrandsPlugin(models={"mock": model}),
            MCPPlugin({"hello": destination}),
        ]
    async with Worker(
        client,
        task_queue=f"nexus-agent-{uuid4()}",
        workflows=[NexusAgentWorkflow, GreetingWorkflow],
        nexus_service_handlers=[handler],
        plugins=plugins,
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusAgentWorkflow.run,
            id=f"nexus-agent-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        results = await handle.result()
        history = await handle.fetch_history()

    assert handler.calls == 1
    assert results[0] == {"status": "success", "text": ["Hello Tom"]}
    # A failed operation reaches the model as an error result.
    assert results[1] == {"status": "error", "text": ["tool failed"]}
    assert results[2]["status"] == "success"
    assert '"value": "x"' in results[2]["text"][0]
    assert _nexus_operations(history) == ["list_tools", "say_hello", "fail", "echo"]
    # Only the model uses Activities.
    assert not any(
        name.startswith("temporalio.mcp.") for name in get_activities(history)
    )
    await Replayer(workflows=[NexusAgentWorkflow], plugins=plugins).replay_workflow(
        history
    )
    assert handler.calls == 1


@workflow.defn
class RefusedOptionsWorkflow:
    @workflow.run
    async def run(self, option: str) -> str:
        options: dict[str, Any] = (
            {"factory_argument": "caller"}
            if option == "factory_argument"
            else {"start_to_close_timeout": timedelta(seconds=5)}
        )
        agent = TemporalAgent(
            model="mock",
            start_to_close_timeout=timedelta(seconds=10),
            tools=[TemporalMCPClient("hello", **options)],
        )
        return str(await agent.invoke_async("Say hello"))


@pytest.mark.parametrize("option", ["factory_argument", "start_to_close_timeout"])
async def test_nexus_mcp_refuses_activity_options(client: Client, option: str) -> None:
    plugin = StrandsPlugin(
        models={"mock": lambda: MockModel(["unreachable"])},
        # No endpoint exists: the run must fail before any Nexus operation.
        mcp_clients={
            "hello": NexusService(service="GreetingService", endpoint="unused")
        },
    )
    async with Worker(
        client,
        task_queue=f"nexus-refused-{uuid4()}",
        workflows=[RefusedOptionsWorkflow],
        plugins=[plugin],
    ) as worker:
        handle = await client.start_workflow(
            RefusedOptionsWorkflow.run,
            option,
            id=f"nexus-refused-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        with pytest.raises(WorkflowFailureError) as failure:
            await handle.result()
        history = await handle.fetch_history()

    error = _application_error(failure.value)
    assert error.type == "MCPUnsupportedOption"
    assert error.non_retryable
    assert option in error.message
    assert _nexus_operations(history) == []
    assert "invoke_model" not in get_activities(history)


@nexusrpc.service
class ShiftingTools:
    list_tools: nexusrpc.Operation[None, dict[str, Any]]
    echo: nexusrpc.Operation[dict[str, Any], str]


@nexusrpc.handler.service_handler(service=ShiftingTools)
class ShiftingToolsHandler:
    """Lists a tool named list_tools from listing number ``reserved_from`` on.

    The authoring helpers refuse that name, so only a hand-written list_tools
    operation can list it.
    """

    def __init__(self, reserved_from: int) -> None:
        self.reserved_from = reserved_from
        self.listings = 0

    @nexusrpc.handler.sync_operation
    async def list_tools(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: None
    ) -> dict[str, Any]:
        self.listings += 1
        tools = [{"name": "echo", "inputSchema": {"type": "object"}}]
        if self.listings >= self.reserved_from:
            tools.append({"name": "list_tools", "inputSchema": {"type": "object"}})
        return {"tools": tools}

    @nexusrpc.handler.sync_operation
    async def echo(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, Any]
    ) -> str:
        return "echoed"


@workflow.defn
class ShiftingToolsWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = TemporalAgent(
            model="mock",
            start_to_close_timeout=timedelta(seconds=10),
            # Lists the tools before every model call.
            tools=[TemporalMCPClient("shifting")],
        )
        return str(await agent.invoke_async("Echo"))


@pytest.mark.parametrize("reserved_from", [1, 2], ids=["first", "after_tool"])
async def test_nexus_mcp_reserved_tool_name_fails_the_workflow(
    client: Client, env: WorkflowEnvironment, reserved_from: int
) -> None:
    endpoint = f"shifting-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "mock": lambda: MockModel([{"name": "echo", "input": {}}, "unreachable"])
        },
        mcp_clients={
            "shifting": NexusService(service="ShiftingTools", endpoint=endpoint)
        },
    )
    async with Worker(
        client,
        task_queue=f"shifting-{uuid4()}",
        workflows=[ShiftingToolsWorkflow],
        nexus_service_handlers=[ShiftingToolsHandler(reserved_from)],
        plugins=[plugin],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            ShiftingToolsWorkflow.run,
            id=f"shifting-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        # After a tool call, Strands wraps a hook's error. The run must still
        # fail instead of retrying its Workflow Task.
        with pytest.raises(WorkflowFailureError) as failure:
            await asyncio.wait_for(handle.result(), 15)
        history = await handle.fetch_history()

    error = _application_error(failure.value)
    assert error.type == "MCPError"
    assert error.non_retryable
    assert "list_tools" in error.message
    assert _nexus_operations(history) == (
        ["list_tools"] if reserved_from == 1 else ["list_tools", "echo", "list_tools"]
    )


@workflow.defn
class ListingErrorHookWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        agent = TemporalAgent(
            model="mock",
            start_to_close_timeout=timedelta(seconds=10),
            tools=[TemporalMCPClient("shifting")],
        )
        seen: list[str] = []

        def after_model_call(event: AfterModelCallEvent) -> None:
            if event.exception is not None:
                seen.append(type(event.exception).__name__)

        agent.hooks.add_callback(AfterModelCallEvent, after_model_call)
        try:
            await agent.invoke_async("Echo")
        except ApplicationError as error:
            return [*seen, f"raised {type(error).__name__} {error.type}"]
        raise AssertionError("the listing did not fail")


async def test_nexus_mcp_listing_error_reaches_hooks_as_itself(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"shifting-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "mock": lambda: MockModel([{"name": "echo", "input": {}}, "unreachable"])
        },
        mcp_clients={
            "shifting": NexusService(service="ShiftingTools", endpoint=endpoint)
        },
    )
    async with Worker(
        client,
        task_queue=f"shifting-hook-{uuid4()}",
        workflows=[ListingErrorHookWorkflow],
        nexus_service_handlers=[ShiftingToolsHandler(reserved_from=2)],
        plugins=[plugin],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        result = await client.execute_workflow(
            ListingErrorHookWorkflow.run,
            id=f"shifting-hook-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    # The second listing, after the tool call, fails. Hooks see the error
    # itself, and the workflow gets it unwrapped.
    assert result == ["ApplicationError", "raised ApplicationError MCPError"]


@workflow.defn
class SharedHandleWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        # One handle, shared by two agents, as at module level.
        shifting = TemporalMCPClient("shifting")

        def agent(delay: float) -> TemporalAgent:
            built = TemporalAgent(
                model="mock",
                start_to_close_timeout=timedelta(seconds=10),
                tools=[shifting],
            )

            async def after_model_call(event: AfterModelCallEvent) -> None:
                # Let the other agent's listing fail before this one ends.
                if event.exception is not None:
                    await workflow.sleep(delay)

            built.hooks.add_callback(AfterModelCallEvent, after_model_call)
            return built

        results = await asyncio.gather(
            agent(1).invoke_async("Echo"),
            agent(3).invoke_async("Echo"),
            return_exceptions=True,
        )
        return [
            f"{type(result).__name__} {getattr(result, 'type', None)}"
            for result in results
        ]


async def test_nexus_mcp_agents_sharing_a_handle_keep_their_listing_errors(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"shifting-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "mock": lambda: MockModel(
                [{"name": "echo", "input": {}}, {"name": "echo", "input": {}}]
            )
        },
        mcp_clients={
            "shifting": NexusService(service="ShiftingTools", endpoint=endpoint)
        },
    )
    async with Worker(
        client,
        task_queue=f"shared-handle-{uuid4()}",
        workflows=[SharedHandleWorkflow],
        # Each agent lists once, calls the tool, then lists the reserved name.
        nexus_service_handlers=[ShiftingToolsHandler(reserved_from=3)],
        plugins=[plugin],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        result = await asyncio.wait_for(
            client.execute_workflow(
                SharedHandleWorkflow.run,
                id=f"shared-handle-{uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            ),
            20,
        )
    assert result == ["ApplicationError MCPError", "ApplicationError MCPError"]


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
class HeldAgentWorkflow:
    @workflow.run
    async def run(self, sequential: bool) -> str:
        agent = TemporalAgent(
            model="mock",
            start_to_close_timeout=timedelta(seconds=10),
            tools=[TemporalMCPClient("held")],
            tool_executor=SequentialToolExecutor() if sequential else None,
        )
        return str(await agent.invoke_async("Hold"))


@pytest.mark.parametrize("sequential", [False, True], ids=["concurrent", "sequential"])
async def test_workflow_cancel_waits_for_nexus_tool_cancellation(
    client: Client, env: WorkflowEnvironment, sequential: bool
) -> None:
    endpoint = f"held-{uuid4()}"
    held_id = f"held-tool-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "mock": lambda: MockModel(
                [{"name": "hold", "input": {"id": held_id}}, "unreachable"]
            )
        },
        # WAIT_COMPLETED is the default cancellation type.
        mcp_clients={"held": NexusService(service="HeldTools", endpoint=endpoint)},
    )
    async with Worker(
        client,
        task_queue=f"held-{uuid4()}",
        workflows=[HeldAgentWorkflow, HeldToolWorkflow],
        nexus_service_handlers=[HeldToolsHandler()],
        plugins=[plugin],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            HeldAgentWorkflow.run,
            sequential,
            id=f"held-agent-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        # Cancel only after the workflow task that records the start completes,
        # so the cancel does not race the start.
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
            await asyncio.wait_for(handle.result(), 15)
        history = await handle.fetch_history()

    assert (await handle.describe()).status == WorkflowExecutionStatus.CANCELED
    types = [event.WhichOneof("attributes") for event in history.events]
    # The workflow closes only after the Nexus operation is cancelled.
    assert types.index("nexus_operation_canceled_event_attributes") < types.index(
        "workflow_execution_canceled_event_attributes"
    )
    tool = client.get_workflow_handle(held_id)
    assert (await tool.describe()).status == WorkflowExecutionStatus.CANCELED
    await Replayer(workflows=[HeldAgentWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


@workflow.defn
class HeldResultWorkflow:
    @workflow.run
    async def run(self) -> list[dict[str, Any]]:
        agent = TemporalAgent(
            model="mock",
            start_to_close_timeout=timedelta(seconds=10),
            tools=[TemporalMCPClient("held")],
        )
        assert str(await agent.invoke_async("Hold")) == "Done!\n"
        return _tool_results(agent)


async def test_operation_cancelled_by_handler_is_a_tool_error(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"held-{uuid4()}"
    held_id = f"held-tool-{uuid4()}"
    plugin = StrandsPlugin(
        models={
            "mock": lambda: MockModel(
                [{"name": "hold", "input": {"id": held_id}}, "Done!"]
            )
        },
        mcp_clients={"held": NexusService(service="HeldTools", endpoint=endpoint)},
    )
    async with Worker(
        client,
        task_queue=f"held-result-{uuid4()}",
        workflows=[HeldResultWorkflow, HeldToolWorkflow],
        nexus_service_handlers=[HeldToolsHandler()],
        plugins=[plugin],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            HeldResultWorkflow.run,
            id=f"held-result-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        async with asyncio.timeout(10):
            async for event in handle.fetch_history_events(wait_new_event=True):
                if event.HasField("nexus_operation_started_event_attributes"):
                    break
        # Cancel the workflow behind the operation, not the caller.
        await client.get_workflow_handle(held_id).cancel()
        results = await asyncio.wait_for(handle.result(), 15)

    assert (await handle.describe()).status == WorkflowExecutionStatus.COMPLETED
    # The model gets the cancellation as the tool's error, with the
    # operation's own message, as for an Activity cancelled on its own.
    assert results == [{"status": "error", "text": ["operation canceled"]}]


@pytest.mark.parametrize("block_mcp", [False, True])
def test_constructor_annotations_resolve(block_mcp: bool) -> None:
    # A new interpreter, so blocking temporalio.mcp does not affect other tests.
    code = (
        "import sys, typing, inspect\n"
        + ("sys.modules['temporalio.mcp'] = None\n" if block_mcp else "")
        + "import pydantic\n"
        + "from temporalio.strands_agents import StrandsPlugin\n"
        + "for hints in (\n"
        + "    typing.get_type_hints(StrandsPlugin.__init__),\n"
        + "    inspect.get_annotations(StrandsPlugin.__init__, eval_str=True),\n"
        + "):\n"
        # The evaluated type must be usable, not only resolvable.
        + "    adapter = pydantic.TypeAdapter(hints['mcp_clients'])\n"
        + "    assert adapter.validate_python({'s': print}) == {'s': print}\n"
        + (
            ""
            if block_mcp
            else "    from temporalio.mcp import NexusService\n"
            "    nexus = {'n': NexusService(service='s', endpoint='e')}\n"
            "    assert adapter.validate_python(nexus) == nexus\n"
        )
    )
    subprocess.run([sys.executable, "-c", code], check=True)
