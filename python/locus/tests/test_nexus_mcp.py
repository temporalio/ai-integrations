"""A NexusService in mcp_clients routes an MCP server's tools to Nexus operations."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import uuid
from datetime import timedelta
from typing import Any

import nexusrpc.handler
import pytest
from locus.agent import Agent
from mcp import Client as MCPClient
from mcp.server.mcpserver import MCPServer as SDKMCPServer

from temporalio import nexus, nexusmcp, workflow
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.locus import LocusPlugin, TemporalMCPClient, TemporalModel
from temporalio.mcp import MCPPlugin, NexusService
from temporalio.nexusmcp.workflow import NexusOperationConfig
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from tests.test_mcp import OFFERED, CallsOneTool


@nexusrpc.service
@nexusmcp.service
class Orders:
    lookup_order: nexusrpc.Operation[dict[str, str], str]
    fail_order: nexusrpc.Operation[dict[str, str], str]
    hold: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class LookupOrderWorkflow:
    @workflow.run
    async def run(self, input: dict[str, str]) -> str:
        return f"order {input['order_id']}: shipped"


@workflow.defn
class HeldWorkflow:
    @workflow.run
    async def run(self, _input: dict[str, str]) -> str:
        await workflow.wait_condition(lambda: False)
        return "unreachable"


@nexusrpc.handler.service_handler(service=Orders)
@nexusmcp.service_handler
class OrdersHandler:
    def __init__(self) -> None:
        self.calls = 0

    @nexusmcp.tool(description="Look up an order")
    @nexus.workflow_run_operation
    async def lookup_order(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        self.calls += 1
        return await ctx.start_workflow(
            LookupOrderWorkflow.run, input, id=f"lookup-{ctx.request_id}"
        )

    @nexusmcp.tool(description="Fail")
    @nexusrpc.handler.sync_operation
    async def fail_order(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise ApplicationError("order service is down", non_retryable=True)

    @nexusmcp.tool(description="Run until cancelled")
    @nexus.workflow_run_operation
    async def hold(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        return await ctx.start_workflow(HeldWorkflow.run, input, id=input["id"])


def _model() -> TemporalModel:
    return TemporalModel("m", start_to_close_timeout=timedelta(seconds=30))


def _prompt(tool: str, arguments: dict[str, str]) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


@workflow.defn
class NexusAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        # The same workflow code as for a factory registration.
        orders = TemporalMCPClient("orders")
        agent = Agent(model=_model(), mcp_servers=[orders])
        return (await agent.arun(prompt)).message or ""


@workflow.defn
class ClientSummaryAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        orders = TemporalMCPClient("orders", summary="client")
        agent = Agent(model=_model(), mcp_servers=[orders])
        return (await agent.arun(prompt)).message or ""


@workflow.defn
class NexusToolResultWorkflow:
    @workflow.run
    async def run(self) -> dict[str, Any]:
        orders = TemporalMCPClient("orders", allowed_tools=["fail_order"])
        weather = TemporalMCPClient("weather")
        tools = await orders.load_tools()
        # A second load reuses the cached listing.
        await orders.load_tools()
        output = await tools[0].fn(order_id="ORD-7842")
        # Without the cache, each load lists the tools again.
        uncached = TemporalMCPClient("orders", prefix="shop", cache_tools=False)
        await uncached.load_tools()
        prefixed = await uncached.load_tools()
        return {
            "tools": [tool.name for tool in tools],
            "prefixed": sorted(tool.name for tool in prefixed),
            "weather": [tool.name for tool in await weather.load_tools()],
            "text": str(output),
            "is_error": output.is_error,
        }


@workflow.defn
class ActivityOptionWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        orders = TemporalMCPClient(
            "orders", start_to_close_timeout=timedelta(seconds=30)
        )
        # Locus skips a server whose listing fails, so the option must fail
        # the run before the agent lists the tools.
        agent = Agent(model=_model(), mcp_servers=[orders])
        return (await agent.arun(prompt)).message or ""


def _weather() -> MCPClient:
    server = SDKMCPServer("weather")

    @server.tool()
    def forecast() -> str:  # pyright: ignore[reportUnusedFunction]
        return "sunny"

    return MCPClient(server)


def _plugin(endpoint: str, summary: str | None = None) -> LocusPlugin:
    return LocusPlugin(
        models={"m": CallsOneTool},
        mcp_clients={
            "orders": NexusService(
                service="Orders",
                endpoint=endpoint,
                nexus_operation_config=NexusOperationConfig(summary=summary),
            ),
            "weather": _weather,
        },
    )


async def _worker(
    client: Client,
    env: WorkflowEnvironment,
    plugin: LocusPlugin,
    endpoint: str,
    *workflows: Any,
    handler: OrdersHandler | None = None,
    **kwargs: Any,
) -> tuple[Client, Worker]:
    config = client.config()
    config["plugins"] = [plugin]
    client = Client(**config)
    task_queue = f"locus-nexus-{uuid.uuid4()}"
    worker = Worker(
        client,
        task_queue=task_queue,
        workflows=[*workflows, LookupOrderWorkflow, HeldWorkflow],
        nexus_service_handlers=[handler or OrdersHandler()],
        **kwargs,
    )
    await env.create_nexus_endpoint(endpoint, task_queue)
    return client, worker


def _nexus_operations(history: Any) -> list[tuple[str, str]]:
    return [
        (
            event.nexus_operation_scheduled_event_attributes.operation,
            json.loads(event.user_metadata.summary.data or b'""'),
        )
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
    ]


def _activities(history: Any) -> list[str]:
    return [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField("activity_task_scheduled_event_attributes")
    ]


async def test_agent_calls_nexus_tools_without_activities(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"orders-{uuid.uuid4()}"
    plugin = _plugin(endpoint)
    handler = OrdersHandler()
    client, worker = await _worker(
        client,
        env,
        plugin,
        endpoint,
        NexusAgentWorkflow,
        handler=handler,
        max_cached_workflows=0,
    )
    OFFERED.clear()
    async with worker:
        handle = await client.start_workflow(
            NexusAgentWorkflow.run,
            _prompt("lookup_order", {"order_id": "ORD-7842"}),
            id=f"nexus-{uuid.uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=60),
        )
        assert await handle.result() == "Done: order ORD-7842: shipped"
    history = await handle.fetch_history()
    assert OFFERED[0] == ["fail_order", "hold", "lookup_order"]
    assert handler.calls == 1
    # A tool call's operation summary is the tool's name, as for an Activity.
    assert _nexus_operations(history) == [
        ("list_tools", ""),
        ("lookup_order", "lookup_order"),
    ]
    assert _activities(history) == ["locus_model_complete", "locus_model_complete"]
    await Replayer(workflows=[NexusAgentWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


async def test_failed_nexus_operation_is_a_tool_error_beside_factory_tools(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"orders-{uuid.uuid4()}"
    client, worker = await _worker(
        client, env, _plugin(endpoint), endpoint, NexusToolResultWorkflow
    )
    async with worker:
        handle = await client.start_workflow(
            NexusToolResultWorkflow.run,
            id=f"nexus-{uuid.uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=60),
        )
        result = await handle.result()
    assert result["tools"] == ["fail_order"]
    assert result["weather"] == ["forecast"]
    assert result["is_error"] is True
    assert "order service is down" in result["text"]
    history = await handle.fetch_history()
    assert result["prefixed"] == ["shop_fail_order", "shop_hold", "shop_lookup_order"]
    assert [op for op, _ in _nexus_operations(history)] == [
        "list_tools",
        "fail_order",
        "list_tools",
        "list_tools",
    ]
    assert _activities(history) == ["temporalio.mcp.weather.list-tools"]


async def test_activity_options_on_a_nexus_route_fail_before_any_operation(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"orders-{uuid.uuid4()}"
    client, worker = await _worker(
        client, env, _plugin(endpoint), endpoint, ActivityOptionWorkflow
    )
    async with worker:
        handle = await client.start_workflow(
            ActivityOptionWorkflow.run,
            _prompt("lookup_order", {"order_id": "ORD-7842"}),
            id=f"nexus-{uuid.uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        with pytest.raises(WorkflowFailureError) as failure:
            await handle.result()
    cause = failure.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "MCPUnsupportedOption"
    assert cause.non_retryable
    assert "start_to_close_timeout" in str(cause)
    history = await handle.fetch_history()
    assert _nexus_operations(history) == []
    assert _activities(history) == []


@pytest.mark.parametrize(
    ("workflow_class", "summary"),
    [(NexusAgentWorkflow, "orders"), (ClientSummaryAgentWorkflow, "client")],
)
async def test_summary_precedence_on_a_nexus_route(
    client: Client, env: WorkflowEnvironment, workflow_class: Any, summary: str
) -> None:
    # The registration sets summary "orders". A client summary overrides it.
    endpoint = f"orders-{uuid.uuid4()}"
    client, worker = await _worker(
        client, env, _plugin(endpoint, summary="orders"), endpoint, workflow_class
    )
    async with worker:
        handle = await client.start_workflow(
            workflow_class.run,
            _prompt("lookup_order", {"order_id": "ORD-7842"}),
            id=f"nexus-{uuid.uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=60),
        )
        assert await handle.result() == "Done: order ORD-7842: shipped"
    assert _nexus_operations(await handle.fetch_history()) == [
        ("list_tools", summary),
        ("lookup_order", summary),
    ]


@workflow.defn
class HeldAgentWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(model=_model(), mcp_servers=[TemporalMCPClient("orders")])
        return (await agent.arun(prompt)).message or ""


async def test_workflow_cancel_waits_for_nexus_tool_cancellation(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"orders-{uuid.uuid4()}"
    plugin = _plugin(endpoint)
    held_id = f"held-{uuid.uuid4()}"
    client, worker = await _worker(client, env, plugin, endpoint, HeldAgentWorkflow)
    async with worker:
        handle = await client.start_workflow(
            HeldAgentWorkflow.run,
            _prompt("hold", {"id": held_id}),
            id=f"nexus-{uuid.uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        # Cancel after the workflow task that sees the operation start, so the
        # cancel does not race the start.
        started = False
        async with asyncio.timeout(20):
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
    # WAIT_COMPLETED, the default: the workflow closes after the operation.
    assert types.index("nexus_operation_canceled_event_attributes") < types.index(
        "workflow_execution_canceled_event_attributes"
    )
    held = client.get_workflow_handle(held_id)
    assert (await held.describe()).status == WorkflowExecutionStatus.CANCELED
    await Replayer(workflows=[HeldAgentWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


async def test_same_nexus_name_in_mcp_plugin_is_rejected(client: Client) -> None:
    service = NexusService(service="Orders", endpoint="unused")
    plugin = LocusPlugin(models={"m": CallsOneTool}, mcp_clients={"orders": service})
    with pytest.raises(ValueError, match="registered more than once"):
        Worker(
            client,
            task_queue="unused",
            workflows=[NexusAgentWorkflow],
            plugins=[plugin, MCPPlugin({"orders": service})],
        )


@pytest.mark.parametrize("block_mcp", [False, True])
def test_constructor_annotations_resolve(block_mcp: bool) -> None:
    # A new interpreter, so blocking temporalio.mcp does not affect other tests.
    code = (
        "import inspect, sys, typing\n"
        + ("sys.modules['temporalio.mcp'] = None\n" if block_mcp else "")
        + "import pydantic\n"
        "from temporalio.locus import LocusPlugin, TemporalMCPClient\n"
        "typing.get_type_hints(TemporalMCPClient.__init__)\n"
        "for hints in (\n"
        "    typing.get_type_hints(LocusPlugin.__init__),\n"
        "    inspect.get_annotations(LocusPlugin.__init__, eval_str=True),\n"
        "):\n"
        "    adapter = pydantic.TypeAdapter(hints['mcp_clients'])\n"
        "    assert adapter.validate_python({'s': print}) == {'s': print}\n"
        "    try:\n"
        "        adapter.validate_python({'s': 42})\n"
        "    except pydantic.ValidationError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('42 was accepted')\n"
        + (
            ""
            if block_mcp
            else "    from temporalio.mcp import NexusService\n"
            "    nexus = {'n': NexusService(service='s', endpoint='e')}\n"
            "    assert adapter.validate_python(nexus) == nexus\n"
        )
    )
    subprocess.run([sys.executable, "-c", code], check=True)
