"""Activity and Nexus tools send text, image and file outputs to the model as a function_tool does.

The Agents SDK turns a tool's ``ToolOutputText``, ``ToolOutputImage`` or ``ToolOutputFileContent``
(or a dict or list of them) into input items for the model, and sends any other value as its
string form. ``activity_as_tool`` and ``nexus_operation_as_tool`` follow the same rule.
"""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from typing import Any, NamedTuple

import nexusrpc
import pytest
from agents import (
    Agent,
    Runner,
    Tool,
    ToolOutputFileContent,
    ToolOutputImage,
    ToolOutputText,
)
from agents.items import ToolCallOutputItem
from pydantic import BaseModel

import temporalio.openai_agents as openai_agents
from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.openai_agents import ModelActivityParameters, OpenAIPayloadConverter
from temporalio.openai_agents.testing import (
    AgentEnvironment,
    ResponseBuilders,
    TestModel,
)
from temporalio.testing import WorkflowEnvironment
from tests.helpers import new_worker
from tests.helpers.nexus import make_nexus_endpoint_name

IMAGE_URL = "https://example.com/chart.png"
IMAGE_ITEM = {"type": "input_image", "image_url": IMAGE_URL}


class Forecast(BaseModel):
    city: str
    temperature: int


@activity.defn
async def chart() -> ToolOutputImage:
    return ToolOutputImage(image_url=IMAGE_URL)


@activity.defn
async def chart_dict() -> dict[str, str]:
    return {"type": "image", "image_url": IMAGE_URL}


@activity.defn
async def captioned_chart() -> list[ToolOutputText | ToolOutputImage]:
    return [ToolOutputText(text="Sales"), ToolOutputImage(image_url=IMAGE_URL)]


@activity.defn
async def file_or_image() -> ToolOutputImage | ToolOutputFileContent:
    return ToolOutputFileContent(file_id="file-abc")


@activity.defn
async def captioned_mixed() -> list[str | ToolOutputImage]:
    return ["Sales", ToolOutputImage(image_url=IMAGE_URL)]


@activity.defn
async def forecast() -> Forecast:
    return Forecast(city="Paris", temperature=20)


@activity.defn
async def tagged_dict() -> dict[str, int]:
    return {"type": 3, "temperature": 20}


@activity.defn
async def captioned_file_or_image() -> list[
    ToolOutputImage | ToolOutputFileContent | dict[str, str]
]:
    return [ToolOutputImage(file_id="file-abc"), {"type": "text", "text": "Sales"}]


@activity.defn
async def scored_caption() -> ToolOutputText | dict[str, Any]:
    return {"text": "Sales", "score": 4}


class CaptionedChart(NamedTuple):
    caption: ToolOutputText
    chart: ToolOutputImage


@activity.defn
async def file_and_image_untagged() -> tuple[ToolOutputFileContent, ToolOutputImage]:
    # The dicts an Activity Worker on an older plugin sends for these models.
    return ({"file_id": "file-abc"}, {"file_id": "file-img"})  # type: ignore[return-value]


@activity.defn
async def captioned_chart_tuple() -> CaptionedChart:
    return CaptionedChart(
        ToolOutputText(text="Sales"), ToolOutputImage(image_url=IMAGE_URL)
    )


ACTIVITIES = {
    "chart": chart,
    "chart_dict": chart_dict,
    "captioned_chart": captioned_chart,
    "file_or_image": file_or_image,
    "captioned_mixed": captioned_mixed,
    "forecast": forecast,
    "tagged_dict": tagged_dict,
    "captioned_file_or_image": captioned_file_or_image,
    "scored_caption": scored_caption,
    "captioned_chart_tuple": captioned_chart_tuple,
    "file_and_image_untagged": file_and_image_untagged,
}


@nexusrpc.service
class ChartService:
    chart: nexusrpc.Operation[str, ToolOutputImage]
    report: nexusrpc.Operation[str, ToolOutputImage | ToolOutputFileContent]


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


@workflow.defn
class ToolOutputWorkflow:
    @workflow.run
    async def run(self, tool: str) -> list[Any]:
        tools: list[Tool]
        if tool in ("chart_nexus", "report_nexus"):
            tools = [
                openai_agents.workflow.nexus_operation_as_tool(
                    ChartService.chart
                    if tool == "chart_nexus"
                    else ChartService.report,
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
        ("chart_dict", [IMAGE_ITEM]),
        ("captioned_chart", [{"type": "input_text", "text": "Sales"}, IMAGE_ITEM]),
        # A file and an image with only a file_id have the same fields.
        ("file_or_image", [{"type": "input_file", "file_id": "file-abc"}]),
        # Not every item is a tool output, so the string is the one main sent.
        (
            "captioned_mixed",
            "['Sales', {'image_url': 'https://example.com/chart.png'}]",
        ),
        # Other values are sent as their string form, as before.
        ("forecast", "{'city': 'Paris', 'temperature': 20}"),
        ("tagged_dict", "{'type': 3, 'temperature': 20}"),
        # The image keeps its type next to a tool output dict.
        (
            "captioned_file_or_image",
            [
                {"type": "input_image", "file_id": "file-abc"},
                {"type": "input_text", "text": "Sales"},
            ],
        ),
        # The return type also allows a plain dict, so this one is not a tool output.
        ("scored_caption", "{'text': 'Sales', 'score': 4}"),
        # The Agents SDK reads a tuple of tool outputs as it reads a list.
        (
            "captioned_chart_tuple",
            [{"type": "input_text", "text": "Sales"}, IMAGE_ITEM],
        ),
        # Without a recorded type, each tuple position's annotation decides.
        (
            "file_and_image_untagged",
            [
                {"type": "input_file", "file_id": "file-abc"},
                {"type": "input_image", "file_id": "file-img"},
            ],
        ),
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


@pytest.mark.requires_local_server
@pytest.mark.parametrize(
    "operation,expected",
    [
        ("chart", [IMAGE_ITEM]),
        # Decoded as the declared union, a file with only a file_id fits the image too.
        ("report", [{"type": "input_file", "file_id": "file-abc"}]),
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
    assert outputs == [expected]


def test_tool_output_payload_data_is_unchanged():
    """The model's type goes in the payload metadata, not the data.

    A run that started before tools sent structured outputs sends a result as its
    string form, and the string must read as it did then.
    """
    converter = OpenAIPayloadConverter()
    for value, data, text in [
        (
            ToolOutputImage(file_id="file-abc"),
            b'{"file_id":"file-abc"}',
            "{'file_id': 'file-abc'}",
        ),
        (
            ["Sales", ToolOutputImage(image_url=IMAGE_URL)],
            b'["Sales",{"image_url":"https://example.com/chart.png"}]',
            "['Sales', {'image_url': 'https://example.com/chart.png'}]",
        ),
    ]:
        (payload,) = converter.to_payloads([value])
        assert payload.data == data
        (decoded,) = converter.from_payloads([payload])
        # Workflow code that decodes the result itself gets the same plain value.
        assert type(decoded) is type(json.loads(data))
        assert str(decoded) == text
