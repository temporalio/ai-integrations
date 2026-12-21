"""Gemini automatic function calling with Nexus-backed MCP servers."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import timedelta
from typing import Any
from uuid import uuid4

import nexusrpc.handler
import pydantic
import pytest
from google.genai import types
from mcp import Client as MCPClient
from mcp.types import PaginatedRequestParams

from temporalio import nexus, nexusmcp, workflow
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.google_genai import TemporalAsyncClient, TemporalMcpClientSession
from temporalio.mcp import MCPPlugin, NexusService
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer
from temporalio.workflow import ActivityConfig
from tests.helpers import new_worker
from tests.test_gemini import make_function_call_response, make_text_response
from tests.test_gemini_mcp import (
    _apply_mcp_plugin,  # pyright: ignore[reportPrivateUsage]
    _echo_session,  # pyright: ignore[reportPrivateUsage]
    _replay_plugin,  # pyright: ignore[reportPrivateUsage]
)


class GreetInput(pydantic.BaseModel):
    name: str


@nexusrpc.service
@nexusmcp.service
class GreetingService:
    say_hello: nexusrpc.Operation[GreetInput, str]
    broken: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class GreetingWorkflow:
    @workflow.run
    async def run(self, input: GreetInput) -> str:
        return f"Hello {input.name}"


@nexusrpc.handler.service_handler(service=GreetingService)
@nexusmcp.service_handler
class GreetingHandler:
    def __init__(self) -> None:
        self.calls = 0

    @nexusmcp.tool(description="Greet someone")
    @nexus.workflow_run_operation
    async def say_hello(
        self, ctx: nexus.WorkflowRunOperationContext, input: GreetInput
    ) -> nexus.WorkflowHandle[str]:
        self.calls += 1
        return await ctx.start_workflow(
            GreetingWorkflow.run, input, id=f"greet-{ctx.request_id}"
        )

    @nexusmcp.tool(description="A tool that always fails")
    @nexusrpc.handler.sync_operation
    async def broken(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise ApplicationError("tool broke", non_retryable=True)


@workflow.defn
class NexusToolWorkflow:
    """Use one Nexus-backed and one Activity-backed MCP server in one request."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    TemporalMcpClientSession("hello"),
                    TemporalMcpClientSession("echo"),
                ]
            ),
        )
        return response.text or ""


def _history_names(history: Any, field: str) -> list[str]:
    names: list[str] = []
    for event in history.events:
        if event.HasField(f"{field}_scheduled_event_attributes"):
            attributes = getattr(event, f"{field}_scheduled_event_attributes")
            names.append(
                attributes.operation
                if field == "nexus_operation"
                else attributes.activity_type.name
            )
    return names


def _function_responses(request_dict: Any) -> list[dict[str, Any]]:
    return [
        part["functionResponse"]
        for content in request_dict["contents"]
        for part in content["parts"]
        if "functionResponse" in part
    ]


async def test_nexus_and_activity_mcp_servers_in_one_request(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"greetings-{uuid4()}"
    handler = GreetingHandler()
    servers = {
        "hello": NexusService(service="GreetingService", endpoint=endpoint),
        "echo": _echo_session,
    }
    new_client, tracker = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("say_hello", {"name": "Tom"}),
            make_function_call_response("echo", {"message": "hi"}),
            make_function_call_response("broken", {}),
            make_text_response("Done!"),
        ],
        mcp_servers=servers,
    )
    async with new_worker(
        new_client,
        NexusToolWorkflow,
        GreetingWorkflow,
        nexus_service_handlers=[handler],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await new_client.start_workflow(
            NexusToolWorkflow.run,
            "greet Tom",
            id=f"gemini-nexus-mcp-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        assert await handle.result() == "Done!"
        history = await handle.fetch_history()

    assert handler.calls == 1
    # generate_content lists the tools of each server once.
    assert _history_names(history, "nexus_operation") == [
        "list_tools",
        "say_hello",
        "broken",
    ]
    assert [
        name
        for name in _history_names(history, "activity_task")
        if name.startswith(("hello-", "echo-"))
    ] == ["echo-list-tools", "echo-call-tool"]
    # The model sees the full Nexus tool schema.
    declarations = tracker.requests[0].request_dict["tools"][0]["functionDeclarations"]  # type: ignore[index]
    hello = next(d for d in declarations if d["name"] == "say_hello")
    assert "name" in hello["parameters"]["properties"]
    # The async tool result and the failed operation reach the model.
    responses = _function_responses(tracker.requests[3].request_dict)
    assert [response["name"] for response in responses] == [
        "say_hello",
        "echo",
        "broken",
    ]
    assert "Hello Tom" in json.dumps(responses[0]["response"]["result"])
    assert "tool broke" in json.dumps(responses[2]["response"]["error"])

    await Replayer(
        workflows=[NexusToolWorkflow, GreetingWorkflow],
        plugins=[_replay_plugin(servers)],
    ).replay_workflow(history)
    assert handler.calls == 1


@workflow.defn
class RejectedOptionWorkflow:
    @workflow.run
    async def run(self, option: str) -> str:
        session = TemporalMcpClientSession(
            "hello",
            activity_config=(
                ActivityConfig(start_to_close_timeout=timedelta(seconds=5))
                if option == "activity_config"
                else None
            ),
        )
        if option == "meta":
            await session.call_tool("say_hello", {"name": "Tom"}, meta={})
        elif option == "read_timeout_seconds":
            await session.call_tool("say_hello", {"name": "Tom"}, 1.0)
        elif option == "progress_callback":

            async def on_progress(
                progress: float, total: float | None, message: str | None
            ) -> None:
                del progress, total, message
                raise AssertionError("no progress is reported")

            await session.call_tool(
                "say_hello", {"name": "Tom"}, progress_callback=on_progress
            )
        elif option == "cursor":
            await session.list_tools(cursor="next")
        elif option == "params":
            await session.list_tools(params=PaginatedRequestParams())
        else:
            await session.list_tools()
        return "unreachable"


@pytest.mark.parametrize(
    "option",
    [
        "activity_config",
        "meta",
        "read_timeout_seconds",
        "progress_callback",
        "cursor",
        "params",
    ],
)
async def test_nexus_route_rejects_unsupported_options(
    client: Client, option: str
) -> None:
    new_client, _ = _apply_mcp_plugin(
        client,
        [],
        # No endpoint exists, so any Nexus operation would stall the workflow.
        mcp_servers={"hello": NexusService(service="GreetingService", endpoint="none")},
    )
    async with new_worker(new_client, RejectedOptionWorkflow) as worker:
        handle = await new_client.start_workflow(
            RejectedOptionWorkflow.run,
            option,
            id=f"gemini-nexus-option-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        with pytest.raises(WorkflowFailureError) as failure:
            await handle.result()
        history = await handle.fetch_history()
    cause = failure.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "MCPUnsupportedOption"
    assert option in str(cause)
    assert cause.non_retryable
    assert _history_names(history, "nexus_operation") == []


@workflow.defn
class CachedToolsWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        session = TemporalMcpClientSession("hello", cache_tools=True)
        first = await session.list_tools()
        first.tools.clear()
        second = await session.list_tools()
        second.tools[0].name = "changed"
        third = await session.list_tools()
        return [tool.name for tool in third.tools]


async def test_nexus_cached_tool_list_is_a_copy(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"greetings-{uuid4()}"
    new_client, _ = _apply_mcp_plugin(
        client,
        [],
        mcp_servers={
            "hello": NexusService(service="GreetingService", endpoint=endpoint)
        },
    )
    async with new_worker(
        new_client, CachedToolsWorkflow, nexus_service_handlers=[GreetingHandler()]
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await new_client.start_workflow(
            CachedToolsWorkflow.run,
            id=f"gemini-nexus-cache-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        assert sorted(await handle.result()) == ["broken", "say_hello"]
        history = await handle.fetch_history()
    assert _history_names(history, "nexus_operation") == ["list_tools"]


@workflow.defn
class EchoOnlyWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        tools = await TemporalMcpClientSession("echo").list_tools()
        return [tool.name for tool in tools.tools]


async def test_factory_keeps_activities_when_mcp_plugin_registers_nexus(
    client: Client,
) -> None:
    # MCPPlugin registers "echo" as a Nexus service. The session follows the
    # registration of GoogleGenAIPlugin, so it still uses its Activities.
    new_client, _ = _apply_mcp_plugin(
        client,
        [],
        mcp_servers={
            "echo": _echo_session,
            "hello": NexusService(service="GreetingService", endpoint="none"),
        },
    )
    async with new_worker(
        new_client,
        EchoOnlyWorkflow,
        plugins=[MCPPlugin({"echo": NexusService(service="Echo", endpoint="none")})],
    ) as worker:
        result = await new_client.execute_workflow(
            EchoOnlyWorkflow.run,
            id=f"gemini-echo-only-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    assert "echo" in result


def test_mcp_plugin_cannot_register_the_same_nexus_name(client: Client) -> None:
    def unused_factory() -> MCPClient:
        raise AssertionError("the factory must not run")

    new_client, _ = _apply_mcp_plugin(
        client,
        [],
        mcp_servers={"hello": NexusService(service="GreetingService", endpoint="e")},
    )
    with pytest.raises(ValueError, match="registered more than once"):
        new_worker(
            new_client,
            EchoOnlyWorkflow,
            plugins=[MCPPlugin({"hello": unused_factory})],
        )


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
class HeldNexusMcpWorkflow:
    @workflow.run
    async def run(self) -> str:
        response = await TemporalAsyncClient().models.generate_content(
            model="gemini-2.5-flash",
            contents="hold",
            config=types.GenerateContentConfig(
                tools=[TemporalMcpClientSession("held")]
            ),
        )
        return response.text or ""


async def test_workflow_cancel_cancels_nexus_mcp_tool(
    client: Client, env: WorkflowEnvironment
) -> None:
    endpoint = f"held-{uuid4()}"
    held_id = f"held-tool-{uuid4()}"
    servers = {"held": NexusService(service="HeldTools", endpoint=endpoint)}
    new_client, tracker = _apply_mcp_plugin(
        client,
        [
            make_function_call_response("hold", {"id": held_id}),
            make_text_response("must not run"),
        ],
        # WAIT_COMPLETED is the default cancellation type.
        mcp_servers=servers,
    )
    async with new_worker(
        new_client,
        HeldNexusMcpWorkflow,
        HeldToolWorkflow,
        nexus_service_handlers=[HeldToolsHandler()],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await new_client.start_workflow(
            HeldNexusMcpWorkflow.run,
            id=f"gemini-held-{uuid4()}",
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

    types_ = [event.WhichOneof("attributes") for event in history.events]
    # The workflow closes as cancelled, after the Nexus operation is cancelled,
    # and does not send the cancelled call back to the model.
    assert types_.index("nexus_operation_canceled_event_attributes") < types_.index(
        "workflow_execution_canceled_event_attributes"
    )
    assert len(tracker.requests) == 1
    tool = new_client.get_workflow_handle(held_id)
    assert (await tool.describe()).status == WorkflowExecutionStatus.CANCELED
    await Replayer(
        workflows=[HeldNexusMcpWorkflow, HeldToolWorkflow],
        plugins=[_replay_plugin(servers)],
    ).replay_workflow(history)


@pytest.mark.parametrize("block_mcp", [False, True])
def test_constructor_annotations_resolve(block_mcp: bool) -> None:
    # A new interpreter, so blocking temporalio.mcp does not affect other tests.
    code = (
        "import sys, typing, inspect\n"
        + ("sys.modules['temporalio.mcp'] = None\n" if block_mcp else "")
        + "import pydantic\n"
        + "from temporalio.google_genai import GoogleGenAIPlugin\n"
        + "for hints in (\n"
        + "    typing.get_type_hints(GoogleGenAIPlugin.__init__),\n"
        + "    inspect.get_annotations(GoogleGenAIPlugin.__init__, eval_str=True),\n"
        + "):\n"
        # The evaluated type must be usable, not only resolvable.
        + "    adapter = pydantic.TypeAdapter(hints['mcp_servers'])\n"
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
            else "from temporalio.mcp import NexusService\n"
            "nexus = {'n': NexusService(service='s', endpoint='e')}\n"
            "adapter = pydantic.TypeAdapter(\n"
            "    typing.get_type_hints(GoogleGenAIPlugin.__init__)['mcp_servers']\n"
            ")\n"
            "assert adapter.validate_python(nexus) == nexus\n"
        )
    )
    subprocess.run([sys.executable, "-c", code], check=True)
