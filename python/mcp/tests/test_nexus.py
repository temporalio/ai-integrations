"""Exercise the shared MCP facade against real Nexus handlers."""

import asyncio
from datetime import timedelta
from typing import Any, cast
from uuid import uuid4

import pytest

from temporalio import workflow
from temporalio.mcp import NexusService, TemporalMCPClient

with workflow.unsafe.imports_passed_through():
    import nexusrpc
    import nexusrpc.handler
    from mcp import Client as MCPClient
    from mcp.server.mcpserver import MCPServer
    from mcp.types import RequestParamsMeta, TextContent

    from temporalio import nexus, nexus_mcp
    from temporalio.client import Client, WorkflowFailureError
    from temporalio.exceptions import ApplicationError, is_cancelled_exception
    from temporalio.mcp import MCPPlugin
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer
    from tests.helpers import new_worker


@nexusrpc.service
@nexus_mcp.service
class Tools:
    echo: nexusrpc.Operation[dict[str, str], dict[str, str]]
    fail: nexusrpc.Operation[dict[str, str], str]
    slow: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class SlowTool:
    @workflow.run
    async def run(self, value: dict[str, str]) -> str:
        if value.get("hold"):
            await workflow.wait_condition(lambda: False)
        return value["value"]


@nexusrpc.handler.service_handler(service=Tools)
@nexus_mcp.service_handler
class ToolHandler:
    @nexus_mcp.tool(description="Echo the supplied value")
    @nexusrpc.handler.sync_operation
    async def echo(
        self, _ctx: nexusrpc.handler.StartOperationContext, input: dict[str, str]
    ) -> dict[str, str]:
        return input

    @nexus_mcp.tool(description="Return a tool error")
    @nexusrpc.handler.sync_operation
    async def fail(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise ApplicationError("tool failed", non_retryable=True)

    @nexus_mcp.tool(description="Run a durable tool")
    @nexus.workflow_run_operation
    async def slow(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        return await ctx.start_workflow(SlowTool.run, input, id=input["id"])


@workflow.defn
class MixedToolsWorkflow:
    @workflow.run
    async def run(self, cache_tools: bool) -> list[str]:
        client = TemporalMCPClient("tools", cache_tools_list=cache_tools)
        listing = await client.list_tools()
        assert {tool.name for tool in listing.tools} == {"echo", "fail", "slow"}
        assert client.cached_tools is (listing if cache_tools else None)
        await client.list_tools()
        result = await client.call_tool("echo", {"value": "nexus"})
        assert result.structured_content == {"value": "nexus"}
        failure = await client.call_tool("fail")
        assert failure.is_error
        slow = await client.call_tool(
            "slow", {"value": "async", "id": f"slow-{workflow.info().workflow_id}"}
        )
        upstream = await TemporalMCPClient("upstream").call_tool("echo")
        return [
            cast(TextContent, failure.content[0]).text,
            cast(TextContent, slow.content[0]).text,
            cast(TextContent, upstream.content[0]).text,
        ]


@workflow.defn
class CancelToolWorkflow:
    @workflow.run
    async def run(self, tool_id: str) -> None:
        await TemporalMCPClient("tools").call_tool(
            "slow", {"value": "held", "id": tool_id, "hold": "yes"}
        )


@workflow.defn
class UnsupportedWorkflow:
    @workflow.run
    async def run(self, mode: str) -> str:
        client = TemporalMCPClient(
            "tools",
            activity_config=(
                {"start_to_close_timeout": timedelta(seconds=1)}
                if mode == "activity_config"
                else None
            ),
            factory_argument="tenant" if mode == "factory_argument" else None,
        )
        try:
            if mode == "meta":
                await client.call_tool(
                    "echo", meta=cast(RequestParamsMeta, {"tenant": "acme"})
                )
            elif mode == "get_prompt":
                await client.get_prompt("prompt")
            elif mode == "read_resource":
                await client.read_resource("test://resource")
            elif mode.startswith("list_"):
                await getattr(client, mode)()
            else:
                await client.list_tools()
        except ApplicationError as error:
            assert error.non_retryable
            return error.message
        raise AssertionError("unsupported request was accepted")


def upstream_server() -> MCPServer[Any]:
    server = MCPServer("upstream")

    @server.tool()
    def echo() -> str:  # type: ignore[reportUnusedFunction]
        return "activity"

    return server


@pytest.mark.parametrize("cache_tools", [True, False])
async def test_mixed_transports_and_replay(
    client: Client, env: WorkflowEnvironment, cache_tools: bool
) -> None:
    endpoint = f"mcp-{uuid4()}"
    server = upstream_server()
    plugin = MCPPlugin(
        {
            "tools": NexusService(service="Tools", endpoint=endpoint),
            "upstream": lambda: MCPClient(server),
        }
    )
    async with new_worker(
        client,
        MixedToolsWorkflow,
        SlowTool,
        plugins=[plugin],
        nexus_service_handlers=[ToolHandler()],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            MixedToolsWorkflow.run,
            cache_tools,
            id=f"mixed-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        assert await handle.result() == ["tool failed", "async", "activity"]
        history = await handle.fetch_history()

    operations = [
        event.nexus_operation_scheduled_event_attributes.operation
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
    ]
    assert operations == ["list_tools"] * (1 if cache_tools else 2) + [
        "echo",
        "fail",
        "slow",
    ]
    assert [
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField("activity_task_scheduled_event_attributes")
    ] == ["temporalio.mcp.upstream.call-tool"]
    await Replayer(workflows=[MixedToolsWorkflow], plugins=[plugin]).replay_workflow(
        history
    )


async def test_workflow_cancellation_cancels_nexus_tool(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"cancel-{uuid4()}"
    plugin = MCPPlugin({"tools": NexusService(service="Tools", endpoint=endpoint)})
    async with new_worker(
        client,
        CancelToolWorkflow,
        SlowTool,
        plugins=[plugin],
        nexus_service_handlers=[ToolHandler()],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        tool_id = f"held-{uuid4()}"
        handle = await client.start_workflow(
            CancelToolWorkflow.run,
            tool_id,
            id=f"cancel-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        # Cancel only after the workflow task that processes the start completes.
        # A cancel before that point can race the start and leave the operation
        # running.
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
        with pytest.raises(WorkflowFailureError) as caller_error:
            await handle.result()
        assert caller_error.value.cause is not None
        assert is_cancelled_exception(caller_error.value.cause)
        with pytest.raises(WorkflowFailureError) as tool_error:
            await asyncio.wait_for(client.get_workflow_handle(tool_id).result(), 10)
        assert tool_error.value.cause is not None
        assert is_cancelled_exception(tool_error.value.cause)


@pytest.mark.parametrize(
    "mode",
    [
        "activity_config",
        "factory_argument",
        "meta",
        "list_prompts",
        "get_prompt",
        "list_resources",
        "list_resource_templates",
        "read_resource",
    ],
)
async def test_unsupported_requests_fail_without_scheduling_operations(
    client: Client, mode: str
) -> None:
    plugin = MCPPlugin({"tools": NexusService(service="Tools", endpoint="unused")})
    async with new_worker(client, UnsupportedWorkflow, plugins=[plugin]) as worker:
        handle = await client.start_workflow(
            UnsupportedWorkflow.run,
            mode,
            id=f"unsupported-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=10),
        )
        message = await handle.result()
        if mode in {"activity_config", "factory_argument"}:
            assert "Nexus MCP client 'tools' does not support" in message
        else:
            assert "do not support" in message
        assert not any(
            event.HasField("nexus_operation_scheduled_event_attributes")
            or event.HasField("activity_task_scheduled_event_attributes")
            for event in (await handle.fetch_history()).events
        )


@pytest.mark.parametrize("service,endpoint", [("", "endpoint"), ("service", " ")])
def test_empty_destination_fails_at_registration(service: str, endpoint: str) -> None:
    with pytest.raises(ValueError, match="required"):
        NexusService(service=service, endpoint=endpoint)
