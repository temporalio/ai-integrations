"""Activity and Nexus tools send text, image and file outputs to the model as a function_tool does.

The Agents SDK turns a tool's ``ToolOutputText``, ``ToolOutputImage`` or ``ToolOutputFileContent``
(or a list of them) into input items for the model. ``activity_as_tool`` and
``nexus_operation_as_tool`` do the same when the activity's or operation's declared return
type is one of these models, or a list or tuple of them, and send any other result as its
string form, as before. A result that would have to be rebuilt as a subclass of these
models is sent as a string too.
"""

from __future__ import annotations

import html
import sys
import uuid
from datetime import timedelta
from types import SimpleNamespace
from typing import Annotated, Any, NamedTuple, TypeVar

import nexusrpc
import pytest
from agents import (
    Agent,
    FunctionTool,
    RunContextWrapper,
    Runner,
    Tool,
    ToolOutputFileContent,
    ToolOutputImage,
    ToolOutputText,
)
from agents.items import ToolCallOutputItem
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from typing_extensions import TypeAliasType

import temporalio.openai_agents as openai_agents
from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.common import RawValue
from temporalio.openai_agents import ModelActivityParameters
from temporalio.openai_agents.testing import (
    AgentEnvironment,
    ResponseBuilders,
    TestModel,
)
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import UnsandboxedWorkflowRunner
from tests.helpers import new_worker
from tests.helpers.nexus import make_nexus_endpoint_name

IMAGE_URL = "https://example.com/chart.png"
IMAGE_ITEM = {"type": "input_image", "image_url": IMAGE_URL}
TEXT_ITEM = {"type": "input_text", "text": "Sales"}
DETAILED_IMAGE_ITEM = {"type": "input_image", "file_id": "file-img", "detail": "high"}


class Forecast(BaseModel):
    city: str
    temperature: int


class Note(BaseModel):
    """An ordinary model whose fields look like a text output's."""

    type: str
    text: str
    source: str


class DefaultChart(ToolOutputImage):
    image_url: str | None = IMAGE_URL


class SignedText(ToolOutputText):
    """A text output whose validator needs a validation context."""

    @field_validator("text")
    @classmethod
    def _sign(cls, text: str, info: ValidationInfo) -> str:
        return text + info.context["suffix"]  # type: ignore[index]


class AliasedChart(ToolOutputImage):
    image_url: str = Field(alias="url")  # type: ignore[assignment]


class EscapedText(ToolOutputText):
    """A text output whose validator changes the text it is given."""

    @field_validator("text")
    @classmethod
    def _escape(cls, text: str) -> str:
        return html.escape(text)


def _made_where() -> str:
    return "made in workflow" if workflow.in_workflow() else "made in activity"


class StampedText(ToolOutputText):
    """A text output whose text, when not set, comes from a default factory."""

    text: str = Field(default_factory=_made_where)


class PrefixedText(ToolOutputText):
    """A text output whose before-validator edits its input and needs a validation context."""

    @model_validator(mode="before")
    @classmethod
    def _prefix(cls, data: Any, info: ValidationInfo) -> Any:
        text = data.pop("text")
        data["text"] = info.context["prefix"] + text  # type: ignore[index]
        return data


class CaptionedImage(ToolOutputImage):
    image_url: str = Field(alias="url")  # type: ignore[assignment]
    text: str = Field(alias="caption")


class CaptionedChart(NamedTuple):
    caption: ToolOutputText
    chart: ToolOutputImage


@activity.defn
async def chart() -> ToolOutputImage:
    return ToolOutputImage(image_url=IMAGE_URL)


@activity.defn
async def captioned_chart() -> list[ToolOutputText | ToolOutputImage]:
    return [ToolOutputText(text="Sales"), ToolOutputImage(image_url=IMAGE_URL)]


@activity.defn
async def file_and_image() -> tuple[ToolOutputFileContent, ToolOutputImage]:
    return ToolOutputFileContent(file_id="file-abc"), ToolOutputImage(
        file_id="file-img"
    )


@activity.defn
async def default_chart() -> DefaultChart:
    return DefaultChart()


@activity.defn
async def signed_text() -> SignedText:
    return SignedText.model_validate({"text": "Sales"}, context={"suffix": "!"})


@activity.defn
async def escaped_text() -> EscapedText:
    return EscapedText(text="A & B")


@activity.defn
async def stamped_text() -> StampedText:
    return StampedText()


@activity.defn
async def prefixed_text() -> PrefixedText:
    return PrefixedText.model_validate({"text": "hello"}, context={"prefix": "note: "})


@activity.defn
async def file_or_image() -> ToolOutputImage | ToolOutputFileContent:
    return ToolOutputFileContent(file_id="file-abc")


@activity.defn
async def detailed_image() -> ToolOutputImage | ToolOutputFileContent:
    return ToolOutputImage(file_id="file-img", detail="high")


@activity.defn
async def named_file() -> ToolOutputImage | ToolOutputFileContent:
    return ToolOutputFileContent(file_id="file-abc", filename="report.pdf")


# `type Chart = ToolOutputImage`, spelled so it also runs on Python 3.11.
Chart = TypeAliasType("Chart", ToolOutputImage)


@activity.defn
async def aliased_chart() -> Chart:
    return ToolOutputImage(image_url=IMAGE_URL)


@activity.defn
async def aliased_captions() -> list[ToolOutputText | Chart]:
    return [ToolOutputText(text="Sales"), ToolOutputImage(image_url=IMAGE_URL)]


T = TypeVar("T")
# `type Batch[T] = list[T]`, spelled so it also runs on Python 3.11.
Batch = TypeAliasType("Batch", list[T], type_params=(T,))


@activity.defn
async def batched_charts() -> Batch[ToolOutputImage]:
    return [ToolOutputImage(image_url=IMAGE_URL)]


@activity.defn
async def chart_dict() -> dict[str, str]:
    return {"type": "image", "image_url": IMAGE_URL}


@activity.defn
async def captioned_mixed() -> list[str | ToolOutputImage]:
    return ["Sales", ToolOutputImage(image_url=IMAGE_URL)]


@activity.defn
async def captioned_chart_named() -> CaptionedChart:
    return CaptionedChart(
        ToolOutputText(text="Sales"), ToolOutputImage(image_url=IMAGE_URL)
    )


@activity.defn
async def forecast() -> Forecast:
    return Forecast(city="Paris", temperature=20)


@activity.defn
async def note() -> Note:
    return Note(type="text", text="Done", source="calendar")


@activity.defn
async def plain() -> str:
    return "plain result"


ACTIVITIES = {
    "chart": chart,
    "captioned_chart": captioned_chart,
    "file_and_image": file_and_image,
    "default_chart": default_chart,
    "file_or_image": file_or_image,
    "detailed_image": detailed_image,
    "named_file": named_file,
    "aliased_chart": aliased_chart,
    "aliased_captions": aliased_captions,
    "batched_charts": batched_charts,
    "signed_text": signed_text,
    "escaped_text": escaped_text,
    "stamped_text": stamped_text,
    "prefixed_text": prefixed_text,
    "chart_dict": chart_dict,
    "captioned_mixed": captioned_mixed,
    "captioned_chart_named": captioned_chart_named,
    "forecast": forecast,
    "note": note,
}


@nexusrpc.service
class ChartService:
    chart: nexusrpc.Operation[str, ToolOutputImage]
    report: nexusrpc.Operation[str, ToolOutputImage | ToolOutputFileContent]
    detailed: nexusrpc.Operation[str, ToolOutputImage | ToolOutputFileContent]
    raw: nexusrpc.Operation[str, RawValue]
    aliased: nexusrpc.Operation[str, AliasedChart]
    captioned: nexusrpc.Operation[str, CaptionedImage | ToolOutputText]
    annotated: nexusrpc.Operation[str, list[Annotated[ToolOutputImage, {}]]]


@nexusrpc.handler.service_handler(service=ChartService)
class ChartServiceHandler:
    @nexusrpc.handler.sync_operation
    async def chart(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ) -> ToolOutputImage:
        return ToolOutputImage(image_url=IMAGE_URL)

    @nexusrpc.handler.sync_operation
    async def report(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ) -> ToolOutputImage | ToolOutputFileContent:
        return ToolOutputFileContent(file_id="file-abc")

    @nexusrpc.handler.sync_operation
    async def detailed(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ) -> ToolOutputImage | ToolOutputFileContent:
        return ToolOutputImage(file_id="file-img", detail="high")

    @nexusrpc.handler.sync_operation
    async def raw(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ) -> RawValue:
        return {"answer": 42}  # type: ignore[return-value]

    @nexusrpc.handler.sync_operation
    async def aliased(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ) -> AliasedChart:
        return AliasedChart(url=IMAGE_URL)

    @nexusrpc.handler.sync_operation
    async def captioned(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ) -> CaptionedImage | ToolOutputText:
        return CaptionedImage(url=IMAGE_URL, caption="Sales")

    # No return annotation: nexusrpc compares the handler's return type, read without
    # its Annotated metadata, to the service's, so it takes the service's type instead.
    @nexusrpc.handler.sync_operation
    async def annotated(
        self,
        ctx: nexusrpc.handler.StartOperationContext,  # type: ignore[reportUnusedParameter]
        input: str,  # type: ignore[reportUnusedParameter]
    ):
        return [ToolOutputImage(image_url=IMAGE_URL)]


@workflow.defn
class ToolOutputWorkflow:
    @workflow.run
    async def run(self, tool: str) -> list[Any]:
        tools: list[Tool]
        if tool.endswith("_nexus"):
            tools = [
                openai_agents.workflow.nexus_operation_as_tool(
                    getattr(ChartService, tool.removesuffix("_nexus")),
                    service=ChartService,
                    endpoint=make_nexus_endpoint_name(workflow.info().task_queue),
                    schedule_to_close_timeout=timedelta(seconds=10),
                )
            ]
        else:
            tools = [
                openai_agents.workflow.activity_as_tool(
                    ACTIVITIES[tool], start_to_close_timeout=timedelta(seconds=10)
                )
            ]
        result = await Runner.run(Agent[None](name="A", tools=tools), "Draw it")
        return [
            item.raw_item["output"]  # type: ignore[index]
            for item in result.new_items
            if isinstance(item, ToolCallOutputItem)
        ]


@workflow.defn
class ToolOutputBranchWorkflow:
    """Starts a timer only if the tool output came back as a string."""

    @workflow.run
    async def run(self) -> Any:
        tool = openai_agents.workflow.activity_as_tool(
            chart, start_to_close_timeout=timedelta(seconds=10)
        )
        result = await Runner.run(Agent[None](name="A", tools=[tool]), "Draw it")
        output = next(
            item.raw_item["output"]  # type: ignore[index]
            for item in result.new_items
            if isinstance(item, ToolCallOutputItem)
        )
        if isinstance(output, str):
            await workflow.sleep(timedelta(seconds=1))
        return output


@workflow.defn
class DirectToolWorkflow:
    """Invokes an activity tool directly, with the client's own payload converter."""

    @workflow.run
    async def run(self) -> Any:
        tool = openai_agents.workflow.activity_as_tool(
            plain, start_to_close_timeout=timedelta(seconds=10)
        )
        assert isinstance(tool, FunctionTool)
        return await tool.on_invoke_tool(RunContextWrapper(None), "{}")  # type: ignore[arg-type]


def _model(tool_name: str, arguments: str = "{}") -> TestModel:
    return TestModel.returning_responses(
        [
            ResponseBuilders.tool_call(arguments, tool_name),
            ResponseBuilders.output_message("Done"),
        ]
    )


@pytest.mark.parametrize(
    "tool,expected",
    [
        ("chart", [IMAGE_ITEM]),
        ("captioned_chart", [TEXT_ITEM, IMAGE_ITEM]),
        # Each position of a fixed tuple has its own declared type.
        (
            "file_and_image",
            [
                {"type": "input_file", "file_id": "file-abc"},
                {"type": "input_image", "file_id": "file-img"},
            ],
        ),
        # A file and an image with only a file_id fit both models, so it stays a string.
        ("file_or_image", "{'file_id': 'file-abc'}"),
        # A field only one of them has tells them apart.
        ("detailed_image", [DETAILED_IMAGE_ITEM]),
        (
            "named_file",
            [{"type": "input_file", "file_id": "file-abc", "filename": "report.pdf"}],
        ),
        # A type alias is read as the type it names.
        ("aliased_chart", [IMAGE_ITEM]),
        ("aliased_captions", [TEXT_ITEM, IMAGE_ITEM]),
        ("batched_charts", [IMAGE_ITEM]),
        # A subclass is sent as its string, as before: rebuilding it in the workflow
        # would run its defaults and validators again instead of using what the
        # activity returned.
        ("default_chart", "{}"),
        ("signed_text", "{'text': 'Sales!'}"),
        ("escaped_text", "{'text': 'A &amp; B'}"),
        ("stamped_text", "{}"),
        ("prefixed_text", "{'text': 'note: hello'}"),
        # Declared types that aren't only tool outputs are sent as strings, as before.
        (
            "chart_dict",
            "{'type': 'image', 'image_url': 'https://example.com/chart.png'}",
        ),
        (
            "captioned_mixed",
            "['Sales', {'image_url': 'https://example.com/chart.png'}]",
        ),
        (
            "captioned_chart_named",
            "[{'text': 'Sales'}, {'image_url': 'https://example.com/chart.png'}]",
        ),
        ("forecast", "{'city': 'Paris', 'temperature': 20}"),
        ("note", "{'type': 'text', 'text': 'Done', 'source': 'calendar'}"),
    ],
)
async def test_activity_tool_output(client: Client, tool: str, expected: Any):
    async with AgentEnvironment(
        model=_model(tool),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30)
        ),
    ) as agent_env:
        client = agent_env.applied_on_client(client)
        async with new_worker(
            client, ToolOutputWorkflow, activities=list(ACTIVITIES.values())
        ) as worker:
            outputs = await client.execute_workflow(
                ToolOutputWorkflow.run,
                tool,
                id=f"tool-output-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
    assert outputs == [expected]


async def test_activity_tool_with_default_payload_converter(client: Client):
    """The tool reads results the way main did, so it works without the plugin's converter."""
    async with new_worker(
        client,
        DirectToolWorkflow,
        activities=[plain],
        # Without the plugin, its sandbox passthrough of the Agents SDK isn't set up.
        workflow_runner=UnsandboxedWorkflowRunner(),
    ) as worker:
        output = await client.execute_workflow(
            DirectToolWorkflow.run,
            id=f"tool-output-default-{uuid.uuid4()}",
            task_queue=worker.task_queue,
            execution_timeout=timedelta(seconds=30),
        )
    assert output == "plain result"


@pytest.mark.requires_local_server
@pytest.mark.parametrize(
    "operation,expected",
    [
        ("chart", [IMAGE_ITEM]),
        # Decoded as the declared union, a file with only a file_id also fits the
        # image, so it is sent as the string main sent.
        ("report", str(ToolOutputImage(file_id="file-abc"))),
        # With a field only the image has, it is sent as the image.
        ("detailed", [DETAILED_IMAGE_ITEM]),
        # A RawValue result is decoded and sent as before.
        ("raw", None),
        # Decoded as its one declared model, the result is sent as decoded.
        ("aliased", [IMAGE_ITEM]),
        # A union with a subclass would have to be checked by rebuilding, so it is
        # sent as the string main sent.
        ("captioned", str(CaptionedImage(url=IMAGE_URL, caption="Sales"))),
        # Metadata that can't be hashed doesn't stop an Annotated type being read.
        ("annotated", [IMAGE_ITEM]),
    ],
)
async def test_nexus_tool_output(
    client: Client, env: WorkflowEnvironment, operation: str, expected: Any
):
    if env.supports_time_skipping:
        pytest.skip("Nexus tests don't work with time-skipping server")
    async with AgentEnvironment(
        model=_model(operation, '{"input": "sales"}'),
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30)
        ),
    ) as agent_env:
        client = agent_env.applied_on_client(client)
        async with new_worker(
            client, ToolOutputWorkflow, nexus_service_handlers=[ChartServiceHandler()]
        ) as worker:
            await env.create_nexus_endpoint(
                make_nexus_endpoint_name(worker.task_queue), worker.task_queue
            )
            outputs = await client.execute_workflow(
                ToolOutputWorkflow.run,
                f"{operation}_nexus",
                id=f"nexus-tool-output-{uuid.uuid4()}",
                task_queue=worker.task_queue,
                execution_timeout=timedelta(seconds=30),
            )
    if operation == "raw":
        (output,) = outputs
        assert output.startswith("RawValue(payload=")
        assert '{\\"answer\\":42}' in output
    else:
        assert outputs == [expected]


def test_unpatched_run_does_not_rebuild_tool_outputs(monkeypatch: pytest.MonkeyPatch):
    """A run that started before structured outputs sends the string without running validators."""
    monkeypatch.setattr(
        openai_agents.workflow,
        "temporal_workflow",
        SimpleNamespace(patched=lambda _: False),
    )
    output = openai_agents.workflow._tool_output(  # type: ignore[reportPrivateUsage]
        {"text": "Sales!"}, SignedText
    )
    assert output == "{'text': 'Sales!'}"


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="type statements need Python 3.12"
)
def test_type_statement_alias_is_resolved(monkeypatch: pytest.MonkeyPatch):
    """An activity declared with a ``type`` statement alias sends what the named type does."""
    monkeypatch.setattr(
        openai_agents.workflow,
        "temporal_workflow",
        SimpleNamespace(patched=lambda _: True),
    )
    namespace: dict[str, Any] = {"ToolOutputImage": ToolOutputImage}
    # Not written as a statement, which would be a syntax error on Python 3.11.
    exec("type Chart = ToolOutputImage", namespace)
    output = openai_agents.workflow._tool_output(  # type: ignore[reportPrivateUsage]
        {"image_url": IMAGE_URL}, namespace["Chart"]
    )
    assert output == ToolOutputImage(image_url=IMAGE_URL)


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="type statements need Python 3.12"
)
def test_alias_of_undefined_name_keeps_the_string(monkeypatch: pytest.MonkeyPatch):
    """An alias whose value can't be evaluated sends the string, not an error."""
    monkeypatch.setattr(
        openai_agents.workflow,
        "temporal_workflow",
        SimpleNamespace(patched=lambda _: True),
    )
    namespace: dict[str, Any] = {}
    exec("type Chart = Undefined", namespace)
    output = openai_agents.workflow._tool_output(  # type: ignore[reportPrivateUsage]
        {"image_url": IMAGE_URL}, namespace["Chart"]
    )
    assert output == str({"image_url": IMAGE_URL})


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="type statements need Python 3.12"
)
@pytest.mark.parametrize(
    "statement,annotation,result,expected",
    [
        # A generic alias is read with its type arguments in place of its parameters.
        (
            "type Batch[T] = list[T]",
            "Batch[ToolOutputImage]",
            [{"image_url": IMAGE_URL}],
            [ToolOutputImage(image_url=IMAGE_URL)],
        ),
        (
            "type Swap[A, B] = tuple[B, A]",
            "Swap[ToolOutputImage, ToolOutputText]",
            [{"text": "Sales"}, {"image_url": IMAGE_URL}],
            [ToolOutputText(text="Sales"), ToolOutputImage(image_url=IMAGE_URL)],
        ),
        # An alias that names itself through a union sends the string.
        ("type Value = int | Value", "Value", 5, "5"),
        (
            "type Same[T] = T | Same[T]",
            "Same[ToolOutputImage]",
            {"image_url": IMAGE_URL},
            str({"image_url": IMAGE_URL}),
        ),
        (
            "type Nested[T] = T | Nested[list[T]]",
            "Nested[ToolOutputImage]",
            {"image_url": IMAGE_URL},
            str({"image_url": IMAGE_URL}),
        ),
    ],
)
def test_type_statement_annotations(
    monkeypatch: pytest.MonkeyPatch,
    statement: str,
    annotation: str,
    result: Any,
    expected: Any,
):
    """A return type written with ``type`` statements is read as the type it names."""
    monkeypatch.setattr(
        openai_agents.workflow,
        "temporal_workflow",
        SimpleNamespace(patched=lambda _: True),
    )
    namespace: dict[str, Any] = {
        "ToolOutputImage": ToolOutputImage,
        "ToolOutputText": ToolOutputText,
    }
    exec(statement, namespace)
    output = openai_agents.workflow._tool_output(  # type: ignore[reportPrivateUsage]
        result, eval(annotation, namespace)
    )
    assert output == expected
