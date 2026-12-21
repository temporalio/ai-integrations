"""The tool seam: existing activities and wrapped tools route to activities.

These need LangChain (a tool is a ``BaseTool``) and guard on its import. Each
runs a real workflow that invokes the wrapped tool and asserts it scheduled the
expected activity.
"""

from __future__ import annotations

import asyncio
import functools
import importlib
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Self, TypedDict

import pytest

from temporalio.testing import ActivityEnvironment, WorkflowEnvironment

pytest.importorskip("langchain_core")

from temporalio import activity, workflow  # noqa: E402
from temporalio.client import (  # noqa: E402
    WorkflowFailureError,
    WorkflowHistory,
)
from temporalio.common import RetryPolicy  # noqa: E402
from temporalio.exceptions import (  # noqa: E402
    ActivityError,
    ApplicationError,
    CancelledError,
    RetryState,
    is_cancelled_exception,
)
from temporalio.worker import Replayer, Worker  # noqa: E402
from temporalio.workflow import ActivityConfig  # noqa: E402
from tests.helpers.deepagents import (  # noqa: E402
    all_scheduled_attributes,
    count_scheduled_activities,
    scheduled_activity_attrs,
    scheduled_attributes,
)

with workflow.unsafe.imports_passed_through():
    from temporalio.deepagents import (  # noqa: E402
        DeepAgentsPlugin,
        activity_as_tool,
        run_deep_agent,
        tool_as_activity,
    )
    from temporalio.deepagents._tools import warn_unwrapped_tools  # noqa: E402
    from temporalio.deepagents.testing import (  # noqa: E402
        FakeModel,
        mock_model_provider,
    )
    from temporalio.worker.workflow_sandbox import (  # noqa: E402
        RestrictedWorkflowAccessError,
    )
    from tests.helpers.failing_search_tools import (  # noqa: E402
        DOWN_TOOL,
        FAST_RETRY,
        REJECTED_TOOL,
        down_search,
        rejected_search,
    )
    from tests.prebound_graph import (  # noqa: E402
        EARLY_GRAPH_STREAM,
        EARLY_GRAPH_VISITS,
        fanout_graph,
    )

INVOKE_TOOL = "deepagents.invoke_tool"
# Dedicated queue for tool activities, so tests can prove task-queue routing.
TOOL_TASK_QUEUE = "da-tool-queue"
TEN_SECONDS = ActivityConfig(start_to_close_timeout=timedelta(seconds=10))

# Resolve framework symbols through the imported module to avoid confusing
# the top-level package with this same-named test directory.
create_deep_agent = pytest.importorskip("deepagents").create_deep_agent

from langchain.agents.middleware import (  # noqa: E402
    AgentMiddleware,
    ShellToolMiddleware,
)
from langchain_core.caches import BaseCache  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.output_parsers import (  # noqa: E402
    JsonOutputParser,
    StrOutputParser,
)
from langchain_core.runnables import RunnableLambda, RunnableParallel  # noqa: E402
from langchain_core.tools import BaseTool, StructuredTool, Tool, tool  # noqa: E402
from langgraph.func import (  # noqa: E402  # pyright: ignore[reportMissingTypeStubs]
    entrypoint,
    task,
)
from langgraph.graph import (  # noqa: E402  # pyright: ignore[reportMissingTypeStubs]
    END,
    START,
    StateGraph,
)
from langgraph.prebuilt import InjectedState  # noqa: E402
from pydantic import BaseModel, ConfigDict, ValidationError  # noqa: E402


def pairing_weather(city: str) -> str:
    """Return the weather for a city."""
    return f"weather:{city}"


@tool
def last_user_message(state: Annotated[dict, InjectedState]) -> str:
    """Return the last user message from the conversation."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return f"user said: {message.content}"
    return "No user messages found"


@tool
def message_summary(state: Annotated[dict, InjectedState]) -> str:
    """List the conversation's message types and contents."""
    return ",".join(
        f"{type(m).__name__}:{getattr(m, 'content', '?')}" for m in state["messages"]
    )


@tool
def saved_artifact(state: Annotated[dict, InjectedState]) -> str:
    """Return the first tool result's artifact."""
    for message in state["messages"]:
        if isinstance(message, ToolMessage):
            artifact = message.artifact
            return f"{type(artifact).__name__}:{artifact['page_content']}"
    return "No tool results found"


@tool
def echo_record(record: dict) -> str:
    """Echo a record's tenant and marker fields."""
    return f"{record['tenant']}:{record['__deepagents_tool_arg__']}"


class Record(BaseModel):
    model_config = ConfigDict(extra="allow")
    tenant: str


@tool
def echo_model(record: Record) -> str:
    """Echo a typed record's tenant and marker fields."""
    return f"{record.tenant}:{(record.model_extra or {})['__deepagents_tool_arg__']}"


@activity.defn
async def echo_activity(text: str) -> str:
    return f"echo:{text}"


@activity.defn
async def echo_twice(text: str, /, times: int = 2, sep: str = ",") -> str:
    # `text` is positional-only; the model still passes it by name.
    return sep.join([text] * times)


class EchoActivities:
    @activity.defn
    async def echo_method(self, text: Annotated[str, "The text to echo."]) -> str:
        return f"method:{text}"

    @activity.defn
    async def echo_self_typed(self: Self, text: str) -> str:
        return f"method:{text}"


@activity.defn
class EchoClass:
    """An echo activity whose prefix is set on the worker."""

    # A class-level annotation for the constructor's parameter: without it, the
    # tool built from the constructor failed to build at all.
    prefix: str

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    async def __call__(self, text: Annotated[str, "The text to echo."]) -> str:
        """Echo text with the worker's prefix."""
        return f"{self.prefix}:{text}"


@activity.defn
async def forecast_activity(city: str, days: int, units: str = "C") -> str:
    return f"{city}:{days}:{units}"


@activity.defn
async def quota_activity() -> str:
    return "quota:42"


@workflow.defn
class ActivityAsToolWorkflow:
    @workflow.run
    async def run(self, text: str) -> list[str]:
        calls: list[tuple[Callable[..., Any], dict[str, Any]]] = [
            (echo_activity, {"text": text}),
            # `times` is left out and `sep` is passed: LangChain fills in the
            # default before it calls the tool.
            (echo_twice, {"text": text, "sep": "+"}),
            (EchoActivities.echo_method, {"text": text}),
            (EchoClass, {"text": text}),
        ]
        results = []
        for activity_ref, args in calls:
            tool = activity_as_tool(
                activity_ref,
                activity_options=ActivityConfig(
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=RetryPolicy(maximum_attempts=1),
                ),
            )
            results.append(await tool.ainvoke(args))
        return results


@workflow.defn
class ActivityParametersAsToolWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        forecast = activity_as_tool(forecast_activity, activity_options=TEN_SECONDS)
        quota = activity_as_tool(quota_activity, activity_options=TEN_SECONDS)
        return [
            await forecast.ainvoke({"city": "Paris", "days": 3}),
            await forecast.ainvoke({"city": "Oslo", "days": 1, "units": "F"}),
            await quota.ainvoke({}),
        ]


@workflow.defn
class ToolAsActivityWorkflow:
    @workflow.run
    async def run(self, city: str) -> str:
        def get_weather(city: str) -> str:
            """Look up the weather for a city."""
            return f"sunny in {city}"

        tool = tool_as_activity(
            get_weather, start_to_close_timeout=timedelta(seconds=10)
        )
        # The wrapper returns plain CONTENT (the tool node stamps the model's
        # tool_call_id onto it) — not a pre-built ToolMessage.
        return str(await tool.ainvoke({"city": city}))


@pytest.mark.asyncio
async def test_activity_as_tool(env: WorkflowEnvironment) -> None:
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-act-tool",
        workflows=[ActivityAsToolWorkflow],
        activities=[
            echo_activity,
            echo_twice,
            EchoActivities().echo_method,
            EchoClass("worker"),
        ],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            ActivityAsToolWorkflow.run,
            "hi",
            id=f"da-act-tool-{uuid.uuid4()}",
            task_queue="da-act-tool",
        )
        out = await handle.result()

    # Each activity gets the model's arguments as its own parameters; the
    # callable class's registered instance gets them in __call__.
    assert out == ["echo:hi", "hi+hi", "method:hi", "worker:hi"]
    counts = await count_scheduled_activities(handle)
    assert counts == {
        "echo_activity": 1,
        "echo_twice": 1,
        "echo_method": 1,
        "EchoClass": 1,
    }, counts
    # The tool's own task queue, no heartbeat timeout, the configured
    # start-to-close and the default "tool:<name>" summary.
    attrs = await scheduled_activity_attrs(handle, "echo_activity")
    assert attrs is not None
    assert attrs.task_queue.name == "da-act-tool"
    assert attrs.heartbeat_timeout.ToTimedelta() == timedelta(0)
    assert attrs.start_to_close_timeout.ToTimedelta() == timedelta(seconds=10)
    await Replayer(
        workflows=[ActivityAsToolWorkflow], plugins=[DeepAgentsPlugin()]
    ).replay_workflow(await handle.fetch_history())


@pytest.mark.parametrize("option", ["arg", "args"])
def test_activity_as_tool_rejects_reserved_activity_options(option: str) -> None:
    """arg and args are built from the model's tool call, so the caller can't set them."""
    options: Any = {"start_to_close_timeout": timedelta(seconds=10), option: "x"}
    with pytest.raises(ValueError, match=option):
        activity_as_tool(echo_activity, activity_options=options)


def test_activity_as_tool_requires_a_timeout() -> None:
    """Temporal needs a start-to-close or schedule-to-close timeout; fail at construction."""
    with pytest.raises(ValueError, match="schedule_to_close_timeout"):
        activity_as_tool(echo_activity)
    with pytest.raises(ValueError, match="schedule_to_close_timeout"):
        activity_as_tool(echo_activity, activity_options=ActivityConfig(task_queue="q"))
    # schedule_to_close_timeout alone is enough.
    tool = activity_as_tool(
        echo_activity,
        activity_options=ActivityConfig(
            schedule_to_close_timeout=timedelta(seconds=30)
        ),
    )
    assert tool.name == "echo_activity"


@workflow.defn
class ActivityAsToolOptionsWorkflow:
    @workflow.run
    async def run(self, text: str) -> list[str]:
        options = ActivityConfig(
            start_to_close_timeout=timedelta(seconds=10),
            heartbeat_timeout=timedelta(seconds=3),
            task_queue=TOOL_TASK_QUEUE,
            summary="weather lookup",
        )
        tool = activity_as_tool(
            echo_activity,
            activity_options=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=10),
                heartbeat_timeout=timedelta(seconds=3),
                task_queue=TOOL_TASK_QUEUE,
                summary="echo",
                activity_id="echo-call",
            ),
        )
        # A multi-parameter activity with a defaulted parameter: the options
        # compose with the per-parameter argument mapping.
        forecast = activity_as_tool(forecast_activity, activity_options=options)
        return [
            await tool.ainvoke({"text": text}),
            await forecast.ainvoke({"city": "Paris", "days": 3}),
        ]


@pytest.mark.asyncio
async def test_activity_as_tool_activity_options(env: WorkflowEnvironment) -> None:
    """activity_options carries the full ActivityConfig: the tool activity
    lands on the routed task queue with the heartbeat timeout, start-to-close,
    summary and the caller's activity_id. The routed activity worker has no
    plugin, so the scheduling needs no plugin-side cooperation.
    """
    plugin = DeepAgentsPlugin()
    async with (
        Worker(
            env.client,
            task_queue="da-act-tool-opts",
            workflows=[ActivityAsToolOptionsWorkflow],
            plugins=[plugin],
        ),
        Worker(
            env.client,
            task_queue=TOOL_TASK_QUEUE,
            activities=[echo_activity, forecast_activity],
        ),
    ):
        handle = await env.client.start_workflow(
            ActivityAsToolOptionsWorkflow.run,
            "hi",
            id=f"da-act-tool-opts-{uuid.uuid4()}",
            task_queue="da-act-tool-opts",
        )
        out = await handle.result()

    assert out == ["echo:hi", "Paris:3:C"]
    for name in ("echo_activity", "forecast_activity"):
        attrs = await scheduled_activity_attrs(handle, name)
        assert attrs is not None, name
        assert attrs.task_queue.name == TOOL_TASK_QUEUE
        assert attrs.heartbeat_timeout.ToTimedelta() == timedelta(seconds=3)
        assert attrs.start_to_close_timeout.ToTimedelta() == timedelta(seconds=10)
    echo_attrs = await scheduled_activity_attrs(handle, "echo_activity")
    assert echo_attrs is not None
    assert echo_attrs.activity_id == "echo-call"
    await Replayer(
        workflows=[ActivityAsToolOptionsWorkflow], plugins=[DeepAgentsPlugin()]
    ).replay_workflow(await handle.fetch_history())


class EchoBase:
    async def __call__(self, text: str) -> str:
        """Echo text from the base class."""
        return text


@activity.defn
class DocumentedEchoClass(EchoBase):
    """Echo text from the class docstring."""

    async def __call__(self, text: str) -> str:
        return text


@activity.defn
class InheritedEchoClass(EchoBase):
    async def __call__(self, text: str) -> str:
        return text


@activity.defn
@dataclass
class EchoDataclass(EchoBase):
    # No docstring, so dataclasses writes "EchoDataclass(prefix: 'str')".
    prefix: str


@activity.defn
class StaticEchoClass:
    @staticmethod
    async def __call__(text: str) -> str:
        return text


@activity.defn
class ClassMethodEchoClass:
    @classmethod
    async def __call__(cls, text: str) -> str:
        return text


async def _echo_with(_receiver: object, text: str) -> str:
    return text


@activity.defn
class PartialMethodEchoClass:
    __call__ = functools.partialmethod(_echo_with)


@activity.defn
class PartialKeywordEchoClass:
    # Binding `text` by keyword makes it keyword-only.
    __call__ = functools.partialmethod(_echo_with, text="hi")


@pytest.mark.parametrize(
    "activity_ref, args, description",
    [
        # No `self` for a method passed as Class.method, even annotated (a string
        # here, under `from __future__ import annotations`).
        (
            EchoActivities.echo_method,
            {"text": "The text to echo."},
            "Temporal activity echo_method.",
        ),
        (
            EchoActivities.echo_self_typed,
            {"text": None},
            "Temporal activity echo_self_typed.",
        ),
        # A class offers __call__'s parameters and docstring, not its constructor's
        # or its class docstring.
        (
            EchoClass,
            {"text": "The text to echo."},
            "Echo text with the worker's prefix.",
        ),
        # Without a __call__ docstring, the class's own docstring, else that of
        # an inherited __call__.
        (DocumentedEchoClass, {"text": None}, "Echo text from the class docstring."),
        (InheritedEchoClass, {"text": None}, "Echo text from the base class."),
        # Not the docstring dataclasses writes, which names the constructor's
        # parameters.
        (EchoDataclass, {"text": None}, "Echo text from the base class."),
        # The receiver of each __call__ form is dropped, as an instance binds it.
        (StaticEchoClass, {"text": None}, "Temporal activity StaticEchoClass."),
        (
            ClassMethodEchoClass,
            {"text": None},
            "Temporal activity ClassMethodEchoClass.",
        ),
        (
            PartialMethodEchoClass,
            {"text": None},
            "Temporal activity PartialMethodEchoClass.",
        ),
    ],
)
def test_activity_as_tool_schema(
    activity_ref: Any, args: dict[str, str | None], description: str
) -> None:
    # `args` maps each parameter the model is offered to its description.
    tool = activity_as_tool(activity_ref, activity_options=TEN_SECONDS)
    assert {name: arg.get("description") for name, arg in tool.args.items()} == args
    assert tool.description == description


@activity.defn
class NoCallActivity:
    pass


@activity.defn
class KeywordOnlyActivity:
    async def __call__(self, *, text: str) -> str:
        return text


@activity.defn
async def kwargs_activity(text: str, **extra: str) -> str:
    return text + "".join(extra.values())


class BadAnnotationActivity(EchoClass):
    # Not decorated, so only activity_as_tool reads this annotation.
    async def __call__(self, text: Missing) -> str:  # type: ignore
        return text


@pytest.mark.parametrize(
    "activity_ref, message",
    [
        (NoCallActivity, "to have a __call__"),
        (KeywordOnlyActivity, "keyword-only argument 'text'"),
        (PartialKeywordEchoClass, "partialmethod binds an argument by keyword"),
        (kwargs_activity, r"\*\*extra"),
        (BadAnnotationActivity, "name 'Missing' is not defined"),
        (EchoClass("workflow"), "not an instance of it"),
    ],
)
def test_activity_as_tool_rejects(activity_ref: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        activity_as_tool(activity_ref, activity_options=TEN_SECONDS)


@activity.defn
async def varargs_activity(text: str, *more: str) -> str:
    return text + "".join(more)


@activity.defn
class VarargsClass:
    async def __call__(self, text: str, *more: str) -> str:
        return text + "".join(more)


@activity.defn
async def args_activity(text: str, *args: str) -> str:
    return text + "".join(args)


@activity.defn
async def unannotated_varargs_activity(text: str, *more) -> str:  # pyright: ignore[reportMissingParameterType]
    return text + "".join(more)


@pytest.mark.parametrize(
    ("activity_ref", "function", "name"),
    [
        (varargs_activity, varargs_activity, "more"),
        (VarargsClass, varargs_activity, "more"),
        # A plain parameter named args would clash with Pydantic's own field.
        (args_activity, args_activity, "args"),
        # Without an annotation LangChain still offers an array.
        (unannotated_varargs_activity, unannotated_varargs_activity, "more"),
    ],
)
@pytest.mark.asyncio
async def test_activity_as_tool_spreads_var_positional(
    activity_ref: Any, function: Callable, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # *args is offered as a list, as LangChain's own schema for the function
    # offers it, and spread into the activity's arguments.
    calls: list[Any] = []

    async def execute_activity(_: Any, **kwargs: Any) -> str:
        calls.append(kwargs["args"])
        return "ok"

    monkeypatch.setattr(workflow, "execute_activity", execute_activity)
    tool = activity_as_tool(activity_ref, activity_options=TEN_SECONDS)
    native = StructuredTool.from_function(
        coroutine=function, description="LangChain's schema"
    )
    assert tool.args == native.args
    listed: dict[str, Any] = {"text": "a", name: ["b", "c"]}
    await tool.ainvoke(listed)
    await tool.ainvoke({"text": "a"})
    assert calls == [["a", "b", "c"], ["a"]]
    not_a_list: dict[str, Any] = {"text": "a", name: "bc"}
    with pytest.raises(ValidationError):
        await tool.ainvoke(not_a_list)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_activity_as_tool_passes_each_parameter(
    env: WorkflowEnvironment,
) -> None:
    async with Worker(
        env.client,
        task_queue="da-act-tool-params",
        workflows=[ActivityParametersAsToolWorkflow],
        activities=[forecast_activity, quota_activity],
        plugins=[DeepAgentsPlugin()],
    ):
        out = await env.client.execute_workflow(
            ActivityParametersAsToolWorkflow.run,
            id=f"da-act-tool-params-{uuid.uuid4()}",
            task_queue="da-act-tool-params",
            execution_timeout=timedelta(seconds=30),
        )
    assert out == ["Paris:3:C", "Oslo:1:F", "quota:42"]


@pytest.mark.asyncio
async def test_tool_as_activity(env: WorkflowEnvironment) -> None:
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-tool-act",
        workflows=[ToolAsActivityWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            ToolAsActivityWorkflow.run,
            "Paris",
            id=f"da-tool-act-{uuid.uuid4()}",
            task_queue="da-tool-act",
        )
        out = await handle.result()

    assert "sunny in Paris" in out
    counts = await count_scheduled_activities(handle)
    assert counts[INVOKE_TOOL] == 1, counts
    # Tools are opt-in for heartbeats: no default timeout.
    attrs = await scheduled_attributes(handle, INVOKE_TOOL)
    assert attrs.heartbeat_timeout.ToTimedelta() == timedelta(0)
    assert attrs.start_to_close_timeout.ToTimedelta() == timedelta(seconds=10)


@workflow.defn
class SlowToolHeartbeatWorkflow:
    @workflow.run
    async def run(self, city: str) -> str:
        def get_weather(city: str) -> str:
            """Look up the weather for a city."""
            return f"sunny in {city}"

        tool = tool_as_activity(
            get_weather, start_to_close_timeout=timedelta(minutes=2)
        )
        return str(await tool.ainvoke({"city": city}))


@workflow.defn
class ToolHeartbeatOptionsWorkflow:
    @workflow.run
    async def run(self, city: str) -> str:
        def ping_a(city: str) -> str:
            """Echo a city."""
            return f"a:{city}"

        def ping_b(city: str) -> str:
            """Echo a city."""
            return f"b:{city}"

        # Both tools inherit the plugin's 7 s default; ping_b additionally
        # opts itself out per-tool.
        inherited = tool_as_activity(
            ping_a, start_to_close_timeout=timedelta(minutes=2)
        )
        opted_out = tool_as_activity(
            ping_b,
            start_to_close_timeout=timedelta(minutes=2),
            activity_options={"heartbeat_timeout": None},
        )
        a = await inherited.ainvoke({"city": city})
        b = await opted_out.ainvoke({"city": city})
        return f"{a}|{b}"


@pytest.mark.asyncio
async def test_plugin_tool_activity_heartbeat_boundary(
    env: WorkflowEnvironment,
) -> None:
    """Neither tool path gets a default heartbeat timeout: tools run
    arbitrary application code, so heartbeats are opt-in. The plugin's
    ``invoke_tool`` schedule and a user activity exposed with
    ``activity_as_tool`` both stay untouched."""
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue="da-tool-hb",
        workflows=[ActivityAsToolWorkflow, SlowToolHeartbeatWorkflow],
        activities=[
            echo_activity,
            echo_twice,
            EchoActivities().echo_method,
            EchoClass("worker"),
        ],
        plugins=[plugin],
    ):
        tool_handle = await env.client.start_workflow(
            SlowToolHeartbeatWorkflow.run,
            "Paris",
            id=f"da-tool-hb-tool-{uuid.uuid4()}",
            task_queue="da-tool-hb",
        )
        assert "sunny in Paris" in await tool_handle.result()
        activity_handle = await env.client.start_workflow(
            ActivityAsToolWorkflow.run,
            "hi",
            id=f"da-tool-hb-act-{uuid.uuid4()}",
            task_queue="da-tool-hb",
        )
        assert "echo:hi" in await activity_handle.result()

    tool_attrs = await scheduled_attributes(tool_handle, INVOKE_TOOL)
    assert tool_attrs.heartbeat_timeout.ToTimedelta() == timedelta(0)
    # The user's own activity keeps whatever schedule the caller asked for.
    user_attrs = await scheduled_attributes(activity_handle, "echo_activity")
    assert user_attrs.heartbeat_timeout.ToTimedelta() == timedelta(0)


@pytest.mark.asyncio
async def test_tool_activity_heartbeat_user_options_win(
    env: WorkflowEnvironment,
) -> None:
    """A plugin-wide ``tool_activity_options`` heartbeat opts tools in, and a
    per-tool ``heartbeat_timeout=None`` opts back out."""
    plugin = DeepAgentsPlugin(
        tool_activity_options={"heartbeat_timeout": timedelta(seconds=7)},
    )
    async with Worker(
        env.client,
        task_queue="da-tool-hb-opts",
        workflows=[ToolHeartbeatOptionsWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            ToolHeartbeatOptionsWorkflow.run,
            "Paris",
            id=f"da-tool-hb-opts-{uuid.uuid4()}",
            task_queue="da-tool-hb-opts",
        )
        assert "a:Paris|b:Paris" in await handle.result()

    heartbeats = [
        attrs.heartbeat_timeout.ToTimedelta()
        for attrs in await all_scheduled_attributes(handle, INVOKE_TOOL)
    ]
    assert heartbeats == [timedelta(seconds=7), timedelta(0)]


def test_builtin_tool_in_workflow(recwarn: pytest.WarningsRecorder) -> None:
    # Built-in tool names never warn (they are pure, in-workflow); an unwrapped
    # user tool does warn so the Workflow-vs-Activity choice is conscious.
    warn_unwrapped_tools([SimpleNamespace(name="write_todos")])
    assert len(recwarn) == 0

    warn_unwrapped_tools([SimpleNamespace(name="scrape_website")])
    assert any("scrape_website" in str(w.message) for w in recwarn)


# Requests each model turn saw, captured activity-side. Module state is shared
# with the in-process worker, same as the tool registries.
_captured_requests: list[list] = []


class _RecordingModel(FakeModel):
    """A fake model that records every request, so a test can assert what the
    model was actually shown on a later turn."""

    def __init__(self, responses: Sequence[Any]) -> None:
        super().__init__(responses)

    async def _agenerate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        _captured_requests.append(list(messages))
        return await super()._agenerate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )


def _recording_provider(script: Sequence[Any]) -> Callable[[str], _RecordingModel]:
    """A ``model_provider`` serving ``script`` one scripted turn per model call."""
    cursor = {"i": 0}

    def provider(_model_name: str) -> _RecordingModel:
        reply = script[cursor["i"] % len(script)]
        cursor["i"] += 1
        return _RecordingModel([reply])

    return provider


@workflow.defn
class ToolCallIdPairingWorkflow:
    @workflow.run
    async def run(self, city: str) -> str:
        weather_tool = tool_as_activity(
            pairing_weather, start_to_close_timeout=timedelta(seconds=10)
        )
        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-5",
            tools=[weather_tool],
            system_prompt="Use the weather tool.",
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": f"Weather in {city}?"}]}
        )
        return str(result["messages"][-1].content)


@workflow.defn
class RepeatedToolCallWorkflow:
    @workflow.run
    async def run(self, input: dict, state_snapshot: dict | None = None) -> str:
        tool = tool_as_activity(
            pairing_weather, start_to_close_timeout=timedelta(seconds=10)
        )
        agent = create_deep_agent(model="fake:model", tools=[tool])
        result = await run_deep_agent(
            agent,
            input,
            continue_as_new_after=10_000,
            state_snapshot=state_snapshot,
        )
        return str(result["messages"][-1].content)


@workflow.defn
class InjectedStateToolWorkflow:
    @workflow.run
    async def run(self, question: str) -> list[str]:
        with workflow.unsafe.imports_passed_through():
            from langchain_core.documents import Document
            from langchain_core.messages import AIMessage, ChatMessage, FunctionMessage

        wrapped = (
            last_user_message,
            message_summary,
            saved_artifact,
            echo_record,
            echo_model,
        )
        tools = [
            tool_as_activity(t, start_to_close_timeout=timedelta(seconds=10))
            for t in wrapped
        ]
        agent = create_deep_agent(model="fake:model", tools=tools)
        save_call = {"name": "save", "args": {}, "id": "save-call"}
        messages = [
            ChatMessage(role="critic", content="be brief"),
            FunctionMessage(name="lookup", content="sunny"),
            AIMessage(content="", tool_calls=[save_call]),
            ToolMessage(
                content="saved",
                tool_call_id="save-call",
                artifact=Document(page_content="notes", metadata={"page": 1}),
            ),
            HumanMessage(content=question),
        ]
        result = await agent.ainvoke({"messages": messages})
        return [
            str(m.content)
            for m in result["messages"]
            if m.type == "tool" and m.tool_call_id != "save-call"
        ]


@pytest.mark.asyncio
async def test_wrapped_tool_reads_messages_from_injected_state(
    env: WorkflowEnvironment,
) -> None:
    from langchain_core.messages import AIMessage

    # Arguments that hold the marker key an earlier version of the encoding
    # used, as a dict or as a model, reach the tool unchanged.
    record = {"tenant": "keep", "__deepagents_tool_arg__": "ordinary value"}
    calls = [
        {"name": "last_user_message", "args": {}, "id": "state-call"},
        {"name": "message_summary", "args": {}, "id": "summary-call"},
        {"name": "saved_artifact", "args": {}, "id": "artifact-call"},
        {"name": "echo_record", "args": {"record": record}, "id": "record-call"},
        {"name": "echo_model", "args": {"record": record}, "id": "model-call"},
    ]
    responses = [AIMessage(content="", tool_calls=calls), AIMessage(content="done")]
    plugin = DeepAgentsPlugin(model_provider=mock_model_provider(responses))
    async with Worker(
        env.client,
        task_queue="da-injected-state",
        workflows=[InjectedStateToolWorkflow],
        plugins=[plugin],
    ):
        out = await env.client.execute_workflow(
            InjectedStateToolWorkflow.run,
            "Weather in Paris?",
            id=f"da-injected-state-{uuid.uuid4()}",
            task_queue="da-injected-state",
        )

    # The wrapped tools get LangChain messages, including the legacy chat and
    # function messages, as they do without Temporal. A message's other fields,
    # such as the tool result's Document artifact, keep their JSON form.
    assert out == [
        "user said: Weather in Paris?",
        "ChatMessage:be brief,FunctionMessage:sunny,AIMessage:,ToolMessage:saved,"
        "HumanMessage:Weather in Paris?,AIMessage:",
        "dict:notes",
        "keep:ordinary value",
        "keep:ordinary value",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [False, True])
async def test_invoke_tool_rebuilds_only_recorded_messages(recorded: bool) -> None:
    from langchain_core import messages as lc_messages

    from temporalio.deepagents import _serde
    from temporalio.deepagents._activity import DeepAgentActivities, ToolActivityInput
    from temporalio.deepagents._tools import register_tool
    from temporalio.testing import ActivityEnvironment

    converter = _serde.data_converter.payload_converter

    def send(input: ToolActivityInput) -> ToolActivityInput:
        payloads = converter.to_payloads([input])
        return converter.from_payloads(payloads, [ToolActivityInput])[0]

    register_tool(message_summary)
    # Input from older workflow code records no messages and passes through.
    args: dict[str, Any] = {"state": {"messages": [HumanMessage(content="hi")]}}
    input = ToolActivityInput(
        tool_name="message_summary", tool_call_id="c-1", args=args
    )
    if recorded:
        input.arg_messages = _serde.find_tool_arg_messages(args)
    output = await ActivityEnvironment().run(
        DeepAgentActivities().invoke_tool, send(input)
    )
    expected = "HumanMessage:hi" if recorded else "dict:?"
    assert _serde.load_object(output.message).content == expected

    if recorded:
        # Every recorded message class, chunks included, comes back.
        chunks = [
            lc_messages.AIMessageChunk(content="a"),
            lc_messages.ChatMessageChunk(content="c", role="critic"),
            lc_messages.FunctionMessageChunk(content="f", name="fn"),
            lc_messages.HumanMessageChunk(content="h"),
            lc_messages.SystemMessageChunk(content="s"),
            lc_messages.ToolMessageChunk(content="t", tool_call_id="1"),
        ]
        input = ToolActivityInput(
            tool_name="message_summary",
            tool_call_id="c-2",
            args={"chunks": chunks},
            arg_messages=_serde.find_tool_arg_messages({"chunks": chunks}),
        )
        sent = send(input)
        rebuilt = _serde.load_tool_arg_messages(sent.args, sent.arg_messages)
        assert rebuilt == {"chunks": chunks}


@pytest.mark.asyncio
async def test_wrapped_tool_result_pairs_with_model_tool_call_id(
    env: WorkflowEnvironment,
) -> None:
    """The tool_result the model sees on turn 2 must carry the model's OWN
    tool_call_id. Regression: ``tool_as_activity`` returned the activity-built
    ``ToolMessage`` whose workflow-generated id a real provider (Anthropic)
    rejects as an unpaired ``tool_result`` — offline fakes never validate the
    pairing, so only a live-model run surfaced it. The wrapper now returns
    plain content and the tool node stamps the correct id.
    """
    _captured_requests.clear()

    tool_turn = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "pairing_weather",
                "args": {"city": "Paris"},
                "id": "toolu_scripted_pairing_id",
            }
        ],
    )
    final = AIMessage(content="It is sunny in Paris.")
    plugin = DeepAgentsPlugin(model_provider=_recording_provider([tool_turn, final]))
    async with Worker(
        env.client,
        task_queue="da-toolcall-pairing",
        workflows=[ToolCallIdPairingWorkflow],
        plugins=[plugin],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            ToolCallIdPairingWorkflow.run,
            "Paris",
            id=f"da-toolcall-pairing-{uuid.uuid4()}",
            task_queue="da-toolcall-pairing",
        )
        out = await handle.result()

    assert "sunny" in out.lower()
    # Turn 2's request must contain the tool result under the MODEL's id.
    assert len(_captured_requests) >= 2, len(_captured_requests)
    tool_messages = [m for m in _captured_requests[1] if isinstance(m, ToolMessage)]
    assert tool_messages, _captured_requests[1]
    assert tool_messages[0].tool_call_id == "toolu_scripted_pairing_id", tool_messages[
        0
    ].tool_call_id
    assert "weather:Paris" in str(tool_messages[0].content)


@pytest.mark.asyncio
async def test_repeated_tool_calls_with_same_args_both_run(
    env: WorkflowEnvironment,
) -> None:
    from langchain_core.messages import AIMessage

    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "pairing_weather",
                    "args": {"city": "Paris"},
                    "id": "first-call",
                }
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "pairing_weather",
                    "args": {"city": "Paris"},
                    "id": "second-call",
                }
            ],
        ),
        AIMessage(content="done"),
    ]
    plugin = DeepAgentsPlugin(model_provider=mock_model_provider(responses))
    async with Worker(
        env.client,
        task_queue="da-repeated-tool-calls",
        workflows=[RepeatedToolCallWorkflow],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            RepeatedToolCallWorkflow.run,
            {"messages": [{"role": "user", "content": "Check Paris twice."}]},
            id=f"da-repeated-tool-calls-{uuid.uuid4()}",
            task_queue="da-repeated-tool-calls",
        )
        assert await handle.result() == "done"

    counts = await count_scheduled_activities(handle)
    assert counts[INVOKE_TOOL] == 2, counts


class Count(TypedDict):
    n: int


def count_step(state: Count) -> Count:
    return {"n": state["n"] + 1}


def increment(n: int) -> int:
    return n + 1


def count_route(state: Count) -> str:
    return "done" if state["n"] > 1 else "again"


class SyncOnlyCache(BaseCache):
    # Like LangChain's SQLite cache, it has no async methods of its own.
    def lookup(self, prompt: str, llm_string: str) -> Any:
        return None

    def update(self, prompt: str, llm_string: str, return_val: Any) -> None:
        pass

    def clear(self, **kwargs: Any) -> None:
        pass


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def shout(word: str) -> str:
    return word.upper()


def thread_id() -> int:
    """Return the current thread's id."""
    return threading.get_ident()


class Double(BaseTool):
    name: str = "double"
    description: str = "Double a number."

    def _run(self, n: int) -> int:
        return 2 * n


async def words() -> AsyncIterator[str]:
    yield "a"
    yield "b"


@task
def triple(n: int) -> int:
    return 3 * n


@entrypoint()
async def triple_flow(n: int) -> int:
    return await triple(n)


def count_graph() -> Any:
    graph = StateGraph(Count)
    graph.add_node("step", count_step)
    graph.add_edge(START, "step")
    graph.add_conditional_edges("step", count_route, {"again": "step", "done": END})
    return graph.compile()


# Built when the module is imported, as many graphs are.
COUNT_GRAPH = count_graph()


@workflow.defn
class SyncLangChainCallsWorkflow:
    @workflow.run
    async def run(self, workspace: str) -> list[Any]:
        # Tools, output parsers, a RunnableLambda, a graph's sync node and
        # sync router, and a sync task run in the workflow.
        results: list[Any] = [
            await StructuredTool.from_function(func=add).ainvoke({"a": 1, "b": 2}),
            await Tool.from_function(shout, "shout", "Shout a word.").ainvoke("hi"),
            await Double().ainvoke({"n": 2}),
            await JsonOutputParser().ainvoke('{"x": 1}'),
            [chunk async for chunk in StrOutputParser().atransform(words())],
            await RunnableLambda(increment).ainvoke(1),
            await count_graph().ainvoke({"n": 0}),
            await COUNT_GRAPH.ainvoke({"n": 0}),
            await triple_flow.ainvoke(2),
        ]
        # LangChain's calls for I/O, such as a cache or ShellToolMiddleware,
        # still fail, and so do other callers.
        shell = ShellToolMiddleware(workspace_root=workspace)
        calls: list[Callable[[], Any]] = [
            lambda: SyncOnlyCache().alookup("prompt", "llm"),
            lambda: shell.abefore_agent({"messages": []}, None),  # type: ignore[arg-type]
            lambda: asyncio.to_thread(lambda: "unrelated"),
        ]
        for call in calls:
            try:
                await call()
                results.append("ran")
            except NotImplementedError:
                results.append("rejected")

        visited: list[str] = []
        graph = fanout_graph(visited)
        results.append(await graph.ainvoke({}))
        results.append(
            [state async for state in graph.astream({}, stream_mode="values")][-1]
        )
        # A sync graph whose steps each run one node runs in the workflow.
        results.append(count_graph().invoke({"n": 0}))
        visited.clear()
        EARLY_GRAPH_VISITS.clear()
        # Calls that would run work on LangChain's thread pool are refused,
        # also for a graph built before the Worker.
        graph_calls: list[Callable[[], Any]] = [
            lambda: graph.invoke({}),
            lambda: list(graph.stream({})),
            lambda: list(EARLY_GRAPH_STREAM({})),
            lambda: count_graph().batch([{"n": 0}, {"n": 0}]),
            lambda: RunnableParallel(a=count_graph(), b=count_graph()).invoke({"n": 0}),
        ]
        rejected: list[bool] = []
        for call in graph_calls:
            try:
                call()
                rejected.append(False)
            except RestrictedWorkflowAccessError as err:
                rejected.append("ainvoke" in str(err))
        try:
            await StructuredTool.from_function(
                func=graph_calls[0], name="sync_graph", description="Run a graph."
            ).ainvoke({})
            rejected.append(False)
        except RestrictedWorkflowAccessError as err:
            rejected.append("ainvoke" in str(err))
        results.append([rejected, visited, list(EARLY_GRAPH_VISITS)])
        return results


@pytest.mark.asyncio
async def test_sync_langchain_calls_run_in_the_workflow(
    env: WorkflowEnvironment, tmp_path: Any
) -> None:
    task_queue = f"da-sync-calls-{uuid.uuid4()}"
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[SyncLangChainCallsWorkflow],
        plugins=[DeepAgentsPlugin()],
        max_cached_workflows=0,
    ):
        handle = await env.client.start_workflow(
            SyncLangChainCallsWorkflow.run,
            str(tmp_path),
            id=f"da-sync-calls-{uuid.uuid4()}",
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=10),
        )
        result = await handle.result()
    assert result == [
        3,
        "HI",
        4,
        {"x": 1},
        ["a", "b"],
        2,
        {"n": 2},
        {"n": 2},
        6,
        "rejected",
        "rejected",
        "rejected",
        {"left": True, "right": True},
        {"left": True, "right": True},
        {"n": 2},
        [[True, True, True, True, True, True], [], []],
    ]

    # Sync graph calls still work outside Workflows, including in Activities.
    graph = fanout_graph([])
    assert graph.invoke({}) == {"left": False, "right": False}
    assert ActivityEnvironment().run(graph.invoke, {}) == {
        "left": False,
        "right": False,
    }

    await Replayer(
        workflows=[SyncLangChainCallsWorkflow], plugins=[DeepAgentsPlugin()]
    ).replay_workflow(await handle.fetch_history())

    # Outside a workflow, LangChain still runs a sync tool on a thread.
    tool_thread = await StructuredTool.from_function(func=thread_id).ainvoke({})
    assert tool_thread != threading.get_ident()

    # LangGraph still refuses a timeout on a sync node, whether the node was
    # added before the plugin swapped LangChain's helper or after.
    from langchain_core.runnables.config import run_in_executor

    early = StateGraph(Count)
    with pytest.MonkeyPatch.context() as before_swap:
        before_swap.setattr(
            importlib.import_module("langgraph._internal._runnable"),
            "run_in_executor",
            run_in_executor,
        )
        early.add_node("step", count_step, timeout=1.0)
    late = StateGraph(Count)
    late.add_node("step", count_step, timeout=1.0)
    for graph in (early, late):
        graph.add_edge(START, "step")
        with pytest.raises(ValueError, match="is sync"):
            graph.compile()


# Replay is promised within a major, so these 0.x histories have to replay until
# Deep Agents 1.0.
REPLAY_MAJOR = 0
_HISTORIES = Path(__file__).parent / "histories" / f"{REPLAY_MAJOR}.x"


@workflow.defn
class CaughtSyncToolWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = create_deep_agent(model="fake:model", tools=[add])
        try:
            result = await agent.ainvoke(
                {"messages": [HumanMessage("What is 20 + 22?")]}
            )
        except Exception as err:
            return f"agent failed: {type(err).__name__}"
        return str(result["messages"][-1].content)


@workflow.defn
class SyncGraphWorkflow:
    @workflow.run
    async def run(self) -> Any:
        return fanout_graph([]).invoke({})


@pytest.mark.parametrize(
    ("workflow_class", "fixture"),
    [
        (CaughtSyncToolWorkflow, "sync_tool_error_caught.json"),
        (SyncGraphWorkflow, "sync_graph_on_threads.json"),
    ],
)
async def test_sync_call_histories_from_0x_replay(
    workflow_class: type, fixture: str
) -> None:
    # Recorded on main at cd37f54a with the workflows above, before sync calls
    # ran in the workflow: the agent caught the sync tool's NotImplementedError,
    # and the graph's nodes ran on LangChain's threads. The patch marker keeps
    # both paths for runs without it.
    await Replayer(
        workflows=[workflow_class], plugins=[DeepAgentsPlugin()]
    ).replay_workflow(
        WorkflowHistory.from_json(fixture, (_HISTORIES / fixture).read_text())
    )


# ---------------------------------------------------------------------------
# Terminal tool failures returned to the model through tool-call middleware
# ---------------------------------------------------------------------------
#
# Neither helper converts failures itself. An application that wants a failed
# tool handed to the model adds an ``AgentMiddleware.awrap_tool_call`` hook to
# ``create_deep_agent(middleware=[...])``: by the time the ActivityError reaches
# the hook, Temporal's retry policy has already finished, so the hook only
# decides what the model sees. These tests pin that the hook works for both
# seams, keeps the structured ``status="error"``, replays, can be selective,
# and leaves cancellation alone.


class ReturnToolFailuresToModel(AgentMiddleware):
    """Hand terminal failures of the named tools to the model as error results.

    The same shape as the README example: await the tool, re-raise
    cancellation and failures of tools not listed, and answer the model's own
    tool call with a ``ToolMessage(status="error")`` otherwise.
    """

    def __init__(self, tool_names: Sequence[str]) -> None:
        super().__init__()
        self.tool_names = frozenset(tool_names)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        try:
            return await handler(request)
        except ActivityError as err:
            name = request.tool_call["name"]
            if is_cancelled_exception(err) or name not in self.tool_names:
                raise
            return ToolMessage(
                content=f"{name} is unavailable ({err.cause}); try another source.",
                name=name,
                tool_call_id=request.tool_call["id"],
                status="error",
            )


# Set once the stalled_search body has started, so the cancellation test
# cancels a provably running activity instead of racing a fixed sleep.
_stalled_started = asyncio.Event()


@activity.defn
async def stalled_search(query: str) -> str:
    """Search a source that never answers (outlives this test's cancel)."""
    _stalled_started.set()
    await asyncio.sleep(120)
    return f"never answered {query!r}"


def test_failure_tools_are_registered_before_any_workflow_runs() -> None:
    """A fresh activity worker can resolve either prebound tool immediately.

    The helper module wraps the tools at import, outside the workflow sandbox,
    as the README asks, so the registry holds the worker-side functions.
    """
    from temporalio.deepagents._tools import get_registered_tool

    rejected = get_registered_tool(REJECTED_TOOL.name)
    down = get_registered_tool(DOWN_TOOL.name)
    assert isinstance(rejected, StructuredTool), rejected
    assert rejected.coroutine is rejected_search
    assert isinstance(down, StructuredTool), down
    assert down.coroutine is down_search


async def _agent_final_message(tool: Any, middleware: Sequence[Any] = ()) -> str:
    """Run a one-tool agent on the fixed prompt, return its final message."""
    agent = create_deep_agent(
        model="fake:model", tools=[tool], middleware=list(middleware)
    )
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "search for arXiv:2601.00001"}]}
    )
    return str(result["messages"][-1].content)


def _failing_tool(seam: str, mode: str) -> Any:
    """The failing search tool on ``seam`` (``activity`` / ``tool``), failing
    ``non_retryable`` or after ``exhausted`` retries."""
    body = rejected_search if mode == "non_retryable" else down_search
    retry = None if mode == "non_retryable" else FAST_RETRY
    if seam == "activity":
        return activity_as_tool(
            body,
            activity_options=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=20), retry_policy=retry
            ),
        )
    return REJECTED_TOOL if mode == "non_retryable" else DOWN_TOOL


@workflow.defn
class FailingToolMiddlewareWorkflow:
    @workflow.run
    async def run(self, seam: str, mode: str, recovered: list[str]) -> str:
        """One-tool agent whose tool always fails; the middleware recovers the
        tool names in ``recovered`` and lets every other failure propagate."""
        return await _agent_final_message(
            _failing_tool(seam, mode), [ReturnToolFailuresToModel(recovered)]
        )


@workflow.defn
class FailingToolDefaultWorkflow:
    """Same failing tool with no middleware at all."""

    @workflow.run
    async def run(self, seam: str, mode: str) -> str:
        return await _agent_final_message(_failing_tool(seam, mode))


@workflow.defn
class StalledToolMiddlewareWorkflow:
    @workflow.run
    async def run(self) -> str:
        tool = activity_as_tool(
            stalled_search,
            activity_options=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=120)
            ),
        )
        return await _agent_final_message(
            tool, [ReturnToolFailuresToModel(["stalled_search"])]
        )


def _search_tool_call(tool_name: str) -> AIMessage:
    """A scripted model turn that calls the failing search tool."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": {"query": "arXiv:2601.00001"},
                "id": "call_search",
                "type": "tool_call",
            }
        ],
    )


# Turn the model never reaches when the tool failure fails the run instead.
_UNREACHED = AIMessage(content="unreached")

# The ApplicationError type each failure mode ends with.
_FAILURE_TYPE = {"non_retryable": "SourceRejected", "exhausted": "RuntimeError"}


def _failing_tool_name(mode: str) -> str:
    return rejected_search.__name__ if mode == "non_retryable" else down_search.__name__


def _seam_activities(seam: str) -> list[Callable[..., Any]]:
    """Activities the worker registers for ``seam``.

    Only ``activity_as_tool`` needs the search activities on the worker; a
    ``tool_as_activity`` tool runs through the plugin's ``deepagents.invoke_tool``
    alone, so leaving them out proves that seam does not reach them directly.
    """
    return [rejected_search, down_search] if seam == "activity" else []


def _assert_failed_with_activity_error(exc: WorkflowFailureError, mode: str) -> None:
    """The run failed with the tool's ActivityError, not a bare tool error."""
    cause = exc.cause
    assert isinstance(cause, ActivityError), cause
    assert isinstance(cause.cause, ApplicationError), cause.cause
    assert cause.cause.type == _FAILURE_TYPE[mode], cause.cause


@pytest.mark.asyncio
@pytest.mark.parametrize("seam", ["activity", "tool"])
@pytest.mark.parametrize("mode", ["non_retryable", "exhausted"])
async def test_middleware_hands_failed_tool_to_the_model(
    env: WorkflowEnvironment, seam: str, mode: str
) -> None:
    """A tool activity that failed for good reaches the model as an error result.

    LangGraph's ToolNode re-raises every error but an argument error, so without
    the hook the ActivityError fails the whole run (see the next test). With an
    ``awrap_tool_call`` middleware the run completes, the model's next turn
    carries a ``status="error"`` ToolMessage paired with its own tool call id,
    and the history replays.
    """
    from temporalio.deepagents._tools import get_registered_tool

    _captured_requests.clear()
    tool_name = _failing_tool_name(mode)
    registered_before = get_registered_tool(tool_name)
    plugin = DeepAgentsPlugin(
        model_provider=_recording_provider(
            [
                _search_tool_call(tool_name),
                AIMessage(content="I could not search, so I am reporting the failure."),
            ]
        )
    )
    queue = f"da-tool-failure-{seam}-{mode}"
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[FailingToolMiddlewareWorkflow],
        activities=_seam_activities(seam),
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            FailingToolMiddlewareWorkflow.run,
            args=[seam, mode, [tool_name]],
            id=f"da-tool-failure-{uuid.uuid4()}",
            task_queue=queue,
        )
        out = await handle.result()

    assert "could not search" in out, out
    # The run did not wrap the tool again inside the sandbox: the activity ran
    # the tool the helper module registered at import, as a cold worker would.
    assert get_registered_tool(tool_name) is registered_before
    tool_messages = [m for m in _captured_requests[1] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1, _captured_requests[1]
    message = tool_messages[0]
    assert message.status == "error", message
    assert message.tool_call_id == "call_search", message
    text = str(message.content)
    assert text.startswith(f"{tool_name} is unavailable ("), text
    if mode == "non_retryable":
        assert "source rejected" in text, text
    else:
        assert "search backend down" in text, text
    history = await handle.fetch_history()
    # How Temporal reached the terminal failure: a non-retryable error stops
    # after one attempt, a retryable one runs the bounded policy to its limit.
    # The error text alone cannot tell the two apart.
    events = list(history.events)
    started = {
        e.event_id: e.activity_task_started_event_attributes
        for e in events
        if e.HasField("activity_task_started_event_attributes")
    }
    failed = [
        e.activity_task_failed_event_attributes
        for e in events
        if e.HasField("activity_task_failed_event_attributes")
    ]
    assert len(failed) == 1, failed
    scheduled = {
        e.event_id: e.activity_task_scheduled_event_attributes
        for e in events
        if e.HasField("activity_task_scheduled_event_attributes")
    }
    # The failure came through the seam under test: the search activity itself
    # for activity_as_tool, the plugin's tool activity for tool_as_activity.
    expected_type = tool_name if seam == "activity" else INVOKE_TOOL
    failed_type = scheduled[failed[0].scheduled_event_id].activity_type.name
    assert failed_type == expected_type, failed_type
    attempt = started[failed[0].started_event_id].attempt
    if mode == "non_retryable":
        assert failed[0].retry_state == RetryState.NON_RETRYABLE_FAILURE, failed
        assert attempt == 1, attempt
    else:
        assert failed[0].retry_state == RetryState.MAXIMUM_ATTEMPTS_REACHED, failed
        assert attempt == FAST_RETRY.maximum_attempts, attempt
    # The middleware rebuilds its message from the recorded ActivityError, so
    # replaying the same history must reproduce it without nondeterminism.
    await Replayer(
        workflows=[FailingToolMiddlewareWorkflow], plugins=[DeepAgentsPlugin()]
    ).replay_workflow(history)


@pytest.mark.asyncio
@pytest.mark.parametrize("seam", ["activity", "tool"])
@pytest.mark.parametrize("mode", ["non_retryable", "exhausted"])
async def test_failed_tool_without_middleware_fails_the_run(
    env: WorkflowEnvironment, seam: str, mode: str
) -> None:
    """With no hook, the ActivityError propagates and the run fails."""
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(
            [_search_tool_call(_failing_tool_name(mode)), _UNREACHED]
        )
    )
    queue = f"da-tool-failure-default-{seam}-{mode}"
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[FailingToolDefaultWorkflow],
        activities=_seam_activities(seam),
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            FailingToolDefaultWorkflow.run,
            args=[seam, mode],
            id=f"da-tool-failure-default-{uuid.uuid4()}",
            task_queue=queue,
        )
        with pytest.raises(WorkflowFailureError) as excinfo:
            await handle.result()

    _assert_failed_with_activity_error(excinfo.value, mode)


@pytest.mark.asyncio
async def test_middleware_propagates_failures_of_tools_it_does_not_recover(
    env: WorkflowEnvironment,
) -> None:
    """The hook chooses per tool: a failure of a tool it does not list still
    fails the run, exactly as with no middleware."""
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(
            [_search_tool_call("rejected_search"), _UNREACHED]
        )
    )
    async with Worker(
        env.client,
        task_queue="da-tool-failure-unlisted",
        workflows=[FailingToolMiddlewareWorkflow],
        activities=[rejected_search, down_search],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            FailingToolMiddlewareWorkflow.run,
            args=["activity", "non_retryable", ["some_other_tool"]],
            id=f"da-tool-failure-unlisted-{uuid.uuid4()}",
            task_queue="da-tool-failure-unlisted",
        )
        with pytest.raises(WorkflowFailureError) as excinfo:
            await handle.result()

    _assert_failed_with_activity_error(excinfo.value, "non_retryable")


@pytest.mark.asyncio
async def test_middleware_does_not_swallow_cancellation(
    env: WorkflowEnvironment,
) -> None:
    """Cancelling the run mid-tool must cancel the workflow, not feed the
    cancellation to the model as a tool result."""
    _stalled_started.clear()
    plugin = DeepAgentsPlugin(
        model_provider=mock_model_provider(
            [_search_tool_call("stalled_search"), _UNREACHED]
        )
    )
    async with Worker(
        env.client,
        task_queue="da-tool-failure-cancel",
        workflows=[StalledToolMiddlewareWorkflow],
        activities=[stalled_search],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            StalledToolMiddlewareWorkflow.run,
            id=f"da-tool-failure-cancel-{uuid.uuid4()}",
            task_queue="da-tool-failure-cancel",
        )
        # Cancel only once the activity body is provably running: the pending
        # dispatch must then re-raise through the hook.
        await asyncio.wait_for(_stalled_started.wait(), timeout=30)
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as excinfo:
            await handle.result()

    assert isinstance(excinfo.value.cause, CancelledError), excinfo.value.cause


def _activity_error(cause: BaseException, retry_state: RetryState) -> ActivityError:
    """An ActivityError as the workflow sees it, with ``cause`` as its cause."""
    err = ActivityError(
        "Activity task failed",
        scheduled_event_id=5,
        started_event_id=6,
        identity="test-worker",
        activity_type="stalled_search",
        activity_id="1",
        retry_state=retry_state,
    )
    err.__cause__ = cause
    return err


@pytest.mark.asyncio
async def test_middleware_reraises_cancelled_activity_error() -> None:
    """A cancelled activity of a tool on the recovery list still propagates.

    Cancelling the workflow raises ``asyncio.CancelledError``, which the hook
    never catches, so the end-to-end test above passes without the guard. An
    activity cancelled on its own reaches the hook as an ``ActivityError``
    caused by ``CancelledError`` instead, and only ``is_cancelled_exception``
    keeps the hook from handing that to the model.
    """
    middleware = ReturnToolFailuresToModel(["stalled_search"])
    request = SimpleNamespace(
        tool_call={
            "name": "stalled_search",
            "args": {"query": "arXiv:2601.00001"},
            "id": "call_search",
            "type": "tool_call",
        }
    )
    cancelled = _activity_error(
        CancelledError("Activity cancelled"), RetryState.CANCEL_REQUESTED
    )

    async def raise_cancelled(_request: Any) -> Any:
        raise cancelled

    with pytest.raises(ActivityError) as excinfo:
        await middleware.awrap_tool_call(request, raise_cancelled)
    assert excinfo.value is cancelled

    # Same tool, a non-cancellation cause: the hook recovers it, so the
    # propagation above comes from the cancellation guard, not the tool list.
    async def raise_failed(_request: Any) -> Any:
        raise _activity_error(
            ApplicationError("source rejected", type="SourceRejected"),
            RetryState.NON_RETRYABLE_FAILURE,
        )

    result = await middleware.awrap_tool_call(request, raise_failed)
    assert isinstance(result, ToolMessage), result
    assert result.status == "error", result
    assert result.tool_call_id == "call_search", result
