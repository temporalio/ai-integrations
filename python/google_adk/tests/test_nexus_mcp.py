"""Run ADK agents with tools from a Nexus-backed MCP server."""

import asyncio
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any
from uuid import uuid4

import nexusrpc.handler
import pytest
from google.adk import Agent, Runner
from google.adk.models import BaseLlm, LLMRegistry
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.adk.utils.context_utils import Aclosing
from google.genai import types

from temporalio import nexus, nexusmcp, workflow
from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowFailureError,
    WorkflowHistory,
)
from temporalio.exceptions import ApplicationError, is_cancelled_exception
from temporalio.google_adk import (
    GoogleAdkPlugin,
    TemporalModel,
    TemporalNexusMcpToolSet,
)
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker


@nexusrpc.service
@nexusmcp.service
class AdkTools:
    echo: nexusrpc.Operation[dict[str, str], dict[str, str]]
    fail: nexusrpc.Operation[dict[str, str], str]
    slow: nexusrpc.Operation[dict[str, str], str]
    hidden: nexusrpc.Operation[dict[str, str], str]


@workflow.defn
class SlowTool:
    @workflow.run
    async def run(self, value: dict[str, str]) -> str:
        if value.get("hold"):
            await workflow.wait_condition(lambda: False)
        return value["value"]


@nexusrpc.handler.service_handler(service=AdkTools)
@nexusmcp.service_handler
class AdkToolsHandler:
    def __init__(self) -> None:
        self.calls: list[str] = []

    @nexusmcp.tool(description="Echo the supplied value")
    @nexusrpc.handler.sync_operation
    async def echo(
        self, _ctx: nexusrpc.handler.StartOperationContext, input: dict[str, str]
    ) -> dict[str, str]:
        self.calls.append("echo")
        return input

    @nexusmcp.tool(description="Return a tool error")
    @nexusrpc.handler.sync_operation
    async def fail(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        self.calls.append("fail")
        raise ApplicationError("tool failed", non_retryable=True)

    @nexusmcp.tool(description="Run a durable tool")
    @nexus.workflow_run_operation
    async def slow(
        self, ctx: nexus.WorkflowRunOperationContext, input: dict[str, str]
    ) -> nexus.WorkflowHandle[str]:
        self.calls.append("slow")
        return await ctx.start_workflow(
            SlowTool.run, input, id=input.get("id") or f"slow-{ctx.request_id}"
        )

    @nexusmcp.tool(description="A tool that the filter removes")
    @nexusrpc.handler.sync_operation
    async def hidden(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: dict[str, str]
    ) -> str:
        raise AssertionError("the hidden tool must not be called")


# The model responses of each test, by model name.
_SCRIPTS: dict[str, list[LlmResponse]] = {}


class ScriptedModel(BaseLlm):
    """Returns the first scripted response that is not yet in the conversation."""

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"nexus-mcp-.*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ):  # type: ignore[override]
        for response in _SCRIPTS[self.model]:
            if response.content in llm_request.contents:
                continue
            yield response
            return


def _calls(*calls: tuple[str, dict[str, Any]]) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(function_call=types.FunctionCall(name=name, args=args))
                for name, args in calls
            ],
        )
    )


def _text(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)])
    )


def _script(*responses: LlmResponse) -> str:
    name = f"nexus-mcp-{uuid4()}"
    _SCRIPTS[name] = list(responses)
    return name


@dataclass
class AgentInput:
    model: str
    service: str
    endpoint: str
    tool_filter: list[str] | None = None
    tool_name_prefix: str | None = None
    require_confirmation: bool = False
    # An on_tool_error_callback that answers every tool error.
    handle_tool_errors: bool = False
    # Timeouts in seconds, by NexusOperationConfig key.
    timeouts: dict[str, float] = field(default_factory=dict)


@dataclass
class AgentOutput:
    tools: list[str]
    responses: list[dict[str, Any]]
    text: str | None


def _answer_tool_error(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext, error: Exception
) -> dict[str, Any]:
    del tool, args, tool_context, error
    return {"error": "handled"}


@workflow.defn
class NexusAgentWorkflow:
    @workflow.run
    async def run(self, input: AgentInput) -> AgentOutput:
        config: Any = {
            key: timedelta(seconds=value) for key, value in input.timeouts.items()
        }
        # An event group from the SDK is a valid option.
        config["event_groups"] = [workflow.create_event_group("tools")]
        toolset = TemporalNexusMcpToolSet(
            service=input.service,
            endpoint=input.endpoint,
            nexus_operation_config=config,
            tool_filter=input.tool_filter,
            tool_name_prefix=input.tool_name_prefix,
            require_confirmation=input.require_confirmation,
        )
        agent = Agent(
            name="nexus_agent",
            model=TemporalModel(input.model),
            tools=[toolset],
            on_tool_error_callback=_answer_tool_error
            if input.handle_tool_errors
            else None,
        )
        session_service = InMemorySessionService()
        session = await session_service.create_session(app_name="app", user_id="u")
        runner = Runner(agent=agent, app_name="app", session_service=session_service)
        responses: list[dict[str, Any]] = []
        text = None
        async with Aclosing(
            runner.run_async(
                user_id="u",
                session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text="go")]),
            )
        ) as events:
            async for event in events:
                for part in (event.content and event.content.parts) or []:
                    if part.function_response:
                        responses.append(
                            {
                                "name": part.function_response.name,
                                "response": part.function_response.response,
                            }
                        )
                    if part.text:
                        text = part.text
        tools = await toolset.get_tools_with_prefix()
        return AgentOutput(sorted(tool.name for tool in tools), responses, text)


def _plugin_client(client: Client) -> Client:
    config = client.config()
    config["plugins"] = [GoogleAdkPlugin()]
    return Client(**config)


def _operations(history: WorkflowHistory) -> list[str]:
    return [
        event.nexus_operation_scheduled_event_attributes.operation
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
    ]


async def _run_agent(
    client: Client,
    env: WorkflowEnvironment,
    handler: AdkToolsHandler,
    input: AgentInput,
) -> tuple[AgentOutput, WorkflowHistory]:
    LLMRegistry.register(ScriptedModel)
    client = _plugin_client(client)
    async with Worker(
        client,
        task_queue=str(uuid4()),
        workflows=[NexusAgentWorkflow, SlowTool],
        nexus_service_handlers=[handler],
    ) as worker:
        await env.create_nexus_endpoint(input.endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusAgentWorkflow.run,
            input,
            id=f"nexus-agent-{uuid4()}",
            task_queue=worker.task_queue,
            # The server caps operation timeouts at the workflow's timeout.
            execution_timeout=timedelta(hours=1),
        )
        output = await handle.result()
        return output, await handle.fetch_history()


async def test_agent_calls_nexus_tools_and_replays(
    client: Client, env: WorkflowEnvironment
) -> None:
    model = _script(
        _calls(("ai_echo", {"value": "nexus"}), ("ai_slow", {"value": "async"})),
        _calls(("ai_fail", {})),
        _text("done"),
    )
    handler = AdkToolsHandler()
    output, history = await _run_agent(
        client,
        env,
        handler,
        AgentInput(
            model=model,
            service="AdkTools",
            endpoint=f"adk-{uuid4()}",
            tool_filter=["echo", "fail", "slow"],
            tool_name_prefix="ai",
        ),
    )

    assert output.tools == ["ai_echo", "ai_fail", "ai_slow"]
    assert output.text == "done"
    by_name = {item["name"]: item["response"] for item in output.responses}
    # ADK's McpTool result format, with the MCP field names.
    assert by_name["ai_echo"]["structuredContent"] == {"value": "nexus"}
    assert by_name["ai_slow"]["content"] == [{"type": "text", "text": "async"}]
    # A failed operation is a tool result with isError, not an exception.
    assert by_name["ai_fail"]["isError"] is True
    assert by_name["ai_fail"]["content"][0]["text"] == "tool failed"
    # ADK lists the tools once per invocation. The workflow lists them once more.
    operations = _operations(history)
    assert operations.count("list_tools") == 2
    assert sorted(op for op in operations if op != "list_tools") == [
        "echo",
        "fail",
        "slow",
    ]
    assert sorted(handler.calls) == ["echo", "fail", "slow"]
    # Only the model calls use Activities.
    assert {
        event.activity_task_scheduled_event_attributes.activity_type.name
        for event in history.events
        if event.HasField("activity_task_scheduled_event_attributes")
    } == {"invoke_model"}
    await Replayer(
        workflows=[NexusAgentWorkflow, SlowTool], plugins=[GoogleAdkPlugin()]
    ).replay_workflow(history)


async def test_require_confirmation_pauses_before_the_operation(
    client: Client, env: WorkflowEnvironment
) -> None:
    model = _script(_calls(("echo", {"value": "x"})), _text("done"))
    handler = AdkToolsHandler()
    output, history = await _run_agent(
        client,
        env,
        handler,
        AgentInput(
            model=model,
            service="AdkTools",
            endpoint=f"confirm-{uuid4()}",
            require_confirmation=True,
        ),
    )
    echo = [item for item in output.responses if item["name"] == "echo"]
    assert echo == [
        {
            "name": "echo",
            "response": {
                "error": "This tool call requires confirmation, please approve or reject."
            },
        }
    ]
    assert "echo" not in _operations(history)
    assert handler.calls == []


@pytest.mark.parametrize(
    "timeouts,list_tools,echo",
    [
        # No deadline: both operations get the one-minute default.
        ({}, (60, 0), (60, 0)),
        # start_to_close_timeout bounds only asynchronous operations, so the
        # synchronous list_tools keeps the default. The server caps the
        # start-to-close timeout at the schedule-to-close timeout and sets an
        # unset schedule-to-close timeout to the workflow's timeout.
        ({"start_to_close_timeout": 120}, (60, 60), (3600, 120)),
        # A zero timeout counts as unset.
        ({"schedule_to_close_timeout": 0}, (60, 0), (60, 0)),
        ({"schedule_to_close_timeout": 300}, (300, 0), (300, 0)),
    ],
)
async def test_operation_timeouts(
    client: Client,
    env: WorkflowEnvironment,
    timeouts: dict[str, float],
    list_tools: tuple[int, int],
    echo: tuple[int, int],
) -> None:
    model = _script(_calls(("echo", {"value": "x"})), _text("done"))
    _, history = await _run_agent(
        client,
        env,
        AdkToolsHandler(),
        AgentInput(
            model=model,
            service="AdkTools",
            endpoint=f"timeouts-{uuid4()}",
            timeouts=timeouts,
        ),
    )
    scheduled = {
        attributes.operation: (
            attributes.schedule_to_close_timeout.ToSeconds(),
            attributes.start_to_close_timeout.ToSeconds(),
        )
        for event in history.events
        if event.HasField("nexus_operation_scheduled_event_attributes")
        for attributes in [event.nexus_operation_scheduled_event_attributes]
    }
    assert scheduled == {"list_tools": list_tools, "echo": echo}


@nexusrpc.service
class HeldListTools:
    list_tools: nexusrpc.Operation[None, dict[str, Any]]


@workflow.defn
class HeldListing:
    @workflow.run
    async def run(self) -> dict[str, Any]:
        await workflow.wait_condition(lambda: False)
        return {"tools": []}


@nexusrpc.handler.service_handler(service=HeldListTools)
class HeldListToolsHandler:
    def __init__(self, workflow_id: str) -> None:
        self._workflow_id = workflow_id

    @nexus.workflow_run_operation
    async def list_tools(
        self, ctx: nexus.WorkflowRunOperationContext, _input: None
    ) -> nexus.WorkflowHandle[dict[str, Any]]:
        return await ctx.start_workflow(HeldListing.run, id=self._workflow_id)


@pytest.mark.parametrize(
    "held,handle_tool_errors",
    [("tool", False), ("tool", True), ("listing", False)],
)
async def test_workflow_cancel_waits_for_the_operation(
    client: Client, env: WorkflowEnvironment, held: str, handle_tool_errors: bool
) -> None:
    held_id = f"held-{uuid4()}"
    # A workflow cancel reaches ADK as a cancellation, so neither an error
    # callback nor ADK's handling of a failed listing lets the run go on to
    # this response.
    model = _script(
        _calls(("slow", {"value": "x", "id": held_id, "hold": "1"})), _text("done")
    )
    endpoint = f"cancel-{uuid4()}"
    LLMRegistry.register(ScriptedModel)
    client = _plugin_client(client)
    async with Worker(
        client,
        task_queue=str(uuid4()),
        workflows=[NexusAgentWorkflow, SlowTool, HeldListing],
        nexus_service_handlers=[AdkToolsHandler(), HeldListToolsHandler(held_id)],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        handle = await client.start_workflow(
            NexusAgentWorkflow.run,
            # WAIT_COMPLETED is the default cancellation type.
            AgentInput(
                model=model,
                service="AdkTools" if held == "tool" else "HeldListTools",
                endpoint=endpoint,
                handle_tool_errors=handle_tool_errors,
            ),
            id=f"cancel-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        # Cancel only after the workflow task that processes the start
        # completes, so the cancel does not race the start.
        started = False
        async with asyncio.timeout(10):
            async for event in handle.fetch_history_events(wait_new_event=True):
                if (
                    event.HasField("nexus_operation_started_event_attributes")
                    and event.nexus_operation_started_event_attributes.operation_token
                ):
                    started = True
                elif started and event.HasField(
                    "workflow_task_completed_event_attributes"
                ):
                    break
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as failure:
            await handle.result()
        assert failure.value.cause is not None
        assert is_cancelled_exception(failure.value.cause)
        assert (await handle.describe()).status == WorkflowExecutionStatus.CANCELED
        history = await handle.fetch_history()

    kinds = [event.WhichOneof("attributes") for event in history.events]
    # The workflow closes only after the Nexus operation is cancelled.
    assert kinds.index("nexus_operation_canceled_event_attributes") < kinds.index(
        "workflow_execution_canceled_event_attributes"
    )
    tool = client.get_workflow_handle(held_id)
    assert (await tool.describe()).status == WorkflowExecutionStatus.CANCELED
    await Replayer(
        workflows=[NexusAgentWorkflow, SlowTool, HeldListing],
        plugins=[GoogleAdkPlugin()],
    ).replay_workflow(history)


@nexusrpc.service
class RawTools:
    list_tools: nexusrpc.Operation[None, dict[str, Any]]


@nexusrpc.handler.service_handler(service=RawTools)
class RawToolsHandler:
    # The authoring helpers refuse reserved and empty names, so only a
    # hand-written list_tools operation can list them.
    def __init__(
        self, names: list[str], meta: dict[str, dict[str, Any]] | None = None
    ) -> None:
        self._names = names
        self._meta = meta or {}

    @nexusrpc.handler.sync_operation
    async def list_tools(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: None
    ) -> dict[str, Any]:
        return {
            "tools": [
                {"name": name, "inputSchema": {"type": "object"}}
                | ({"_meta": self._meta[name]} if name in self._meta else {})
                for name in self._names
            ]
        }


@workflow.defn
class ListToolsWorkflow:
    @workflow.run
    async def run(self, endpoint: str, tool_filter: list[str] | None) -> list[str]:
        toolset = TemporalNexusMcpToolSet(
            service="RawTools", endpoint=endpoint, tool_filter=tool_filter
        )
        return [tool.name for tool in await toolset.get_tools()]


async def _list_raw_tools(
    client: Client,
    env: WorkflowEnvironment,
    names: list[str],
    meta: dict[str, dict[str, Any]] | None = None,
    tool_filter: list[str] | None = None,
) -> list[str]:
    endpoint = f"raw-{uuid4()}"
    client = _plugin_client(client)
    async with Worker(
        client,
        task_queue=str(uuid4()),
        workflows=[ListToolsWorkflow],
        nexus_service_handlers=[RawToolsHandler(names, meta)],
    ) as worker:
        await env.create_nexus_endpoint(endpoint, worker.task_queue)
        return await client.execute_workflow(
            ListToolsWorkflow.run,
            args=[endpoint, tool_filter],
            id=f"raw-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )


async def test_tool_names_reserved_by_adk_are_skipped(
    client: Client, env: WorkflowEnvironment
) -> None:
    # McpToolset skips these names and keeps the other tools.
    assert await _list_raw_tools(client, env, ["transfer_to_agent", "b", "a"]) == [
        "a",
        "b",
    ]


_UI_META: dict[str, dict[str, Any]] = {
    "nested": {"ui": {"resourceUri": "ui://app/nested"}},
    "flat": {"ui/resourceUri": "ui://app/flat"},
    "other": {"vendor": {"key": "value"}},
}


async def test_mcp_apps_ui_tools_fail_at_discovery(
    client: Client, env: WorkflowEnvironment
) -> None:
    names = ["nested", "flat", "other", "plain"]
    with pytest.raises(WorkflowFailureError) as failure:
        await _list_raw_tools(client, env, names, _UI_META)
    cause = failure.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.non_retryable
    assert cause.type == "MCPUnsupportedOption"
    assert "['flat', 'nested']" in cause.message
    # The filter removes the UI tools. Other _meta is accepted.
    assert await _list_raw_tools(
        client, env, names, _UI_META, tool_filter=["other", "plain"]
    ) == ["other", "plain"]


@pytest.mark.parametrize(
    "names,error_type,message",
    [
        (["list_tools"], "MCPError", "reserved for the operation that lists tools"),
        ([""], None, "returned a tool without a name"),
    ],
)
async def test_invalid_tool_list_fails_the_workflow(
    client: Client,
    env: WorkflowEnvironment,
    names: list[str],
    error_type: str | None,
    message: str,
) -> None:
    with pytest.raises(WorkflowFailureError) as failure:
        await _list_raw_tools(client, env, names)
    cause = failure.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.non_retryable
    assert cause.type == error_type
    assert message in cause.message


@workflow.defn
class InvalidConfigWorkflow:
    @workflow.run
    async def run(self) -> None:
        config: Any = {"schedule_to_close_timeout": timedelta(seconds=-1)}
        TemporalNexusMcpToolSet(
            service="Tools", endpoint="unused", nexus_operation_config=config
        )


async def test_invalid_config_fails_the_workflow(client: Client) -> None:
    client = _plugin_client(client)
    async with Worker(
        client, task_queue=str(uuid4()), workflows=[InvalidConfigWorkflow]
    ) as worker:
        handle = await client.start_workflow(
            InvalidConfigWorkflow.run,
            id=f"invalid-{uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
        with pytest.raises(WorkflowFailureError) as failure:
            await handle.result()
        history = await handle.fetch_history()
    cause = failure.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "MCPUnsupportedOption"
    assert cause.non_retryable
    assert _operations(history) == []


@pytest.mark.parametrize(
    "config,message",
    [
        ({"retry_policy": None}, "unknown Nexus operation config keys: retry_policy"),
        ({1: None, "nope": None}, "unknown Nexus operation config keys: 1, nope"),
        ([], "nexus_operation_config must be a dict"),
        (False, "nexus_operation_config must be a dict"),
        (
            {"start_to_close_timeout": 60},
            "start_to_close_timeout must be a timedelta",
        ),
        (
            {"schedule_to_start_timeout": timedelta(seconds=-1)},
            "schedule_to_start_timeout must be a timedelta that is not negative",
        ),
        ({"summary": 1}, "summary must be a str or None"),
        ({"cancellation_type": "abandon"}, "cancellation_type must be a"),
        ({"event_groups": ["metrics"]}, "event_groups must be a sequence"),
        ({"event_groups": "metrics"}, "event_groups must be a sequence"),
    ],
)
def test_invalid_config_is_rejected(config: Any, message: str) -> None:
    with pytest.raises(ApplicationError) as failure:
        TemporalNexusMcpToolSet(
            service="Tools", endpoint="endpoint", nexus_operation_config=config
        )
    assert failure.value.type == "MCPUnsupportedOption"
    assert failure.value.non_retryable
    assert message in failure.value.message


@pytest.mark.parametrize("service,endpoint", [("", "endpoint"), ("Tools", " ")])
def test_empty_destination_is_rejected(service: str, endpoint: str) -> None:
    with pytest.raises(ApplicationError) as failure:
        TemporalNexusMcpToolSet(service=service, endpoint=endpoint)
    assert failure.value.type == "MCPUnsupportedOption"
    assert failure.value.non_retryable


def test_config_is_copied_at_construction() -> None:
    config: Any = {"summary": "before"}
    toolset = TemporalNexusMcpToolSet(
        service="Tools", endpoint="endpoint", nexus_operation_config=config
    )
    config["summary"] = "after"
    assert toolset._config == {"summary": "before"}  # pyright: ignore[reportPrivateUsage]


async def test_outside_a_workflow() -> None:
    with pytest.raises(ValueError, match="not_in_workflow_toolset"):
        await TemporalNexusMcpToolSet(service="Tools", endpoint="e").get_tools()

    class LocalToolset:
        async def get_tools(self, _context: Any) -> list[Any]:
            return ["local"]

    toolset = TemporalNexusMcpToolSet(
        service="Tools",
        endpoint="e",
        not_in_workflow_toolset=lambda _argument: LocalToolset(),  # type: ignore[arg-type,return-value]
    )
    assert await toolset.get_tools() == ["local"]


@pytest.mark.parametrize("blocked", [None, "temporalio.nexusmcp", "mcp"])
def test_import_and_annotations(blocked: str | None) -> None:
    # A new interpreter, so blocking a module does not affect other tests.
    block_connector = blocked is not None
    code = (
        "import inspect, sys, typing\n"
        + (f"sys.modules[{blocked!r}] = None\n" if blocked else "")
        + "import temporalio.google_adk as adk\n"
        + "try:\n"
        + "    toolset = adk.TemporalNexusMcpToolSet\n"
        + "except ImportError as error:\n"
        + "    assert 'temporalio-google-adk[nexus]' in str(error), error\n"
        + f"    assert {block_connector}\n"
        + "else:\n"
        + f"    assert not {block_connector}\n"
        + "    hints = typing.get_type_hints(toolset.__init__)\n"
        + "    assert 'nexus_operation_config' in hints\n"
        + "    inspect.get_annotations(toolset.__init__, eval_str=True)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
