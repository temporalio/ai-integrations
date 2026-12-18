"""Message IDs and tool schemas remain consistent across replay."""

from __future__ import annotations

import uuid
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from typing import Any

from temporalio import activity, workflow
from temporalio.deepagents import DeepAgentsPlugin, TemporalModel, _serde
from temporalio.deepagents._message_ids import MESSAGE_IDS_PATCH
from temporalio.deepagents.testing import FakeModel
from temporalio.plugin import SimplePlugin
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import (
    ExecuteWorkflowInput,
    Interceptor,
    Replayer,
    Worker,
    WorkflowInboundInterceptor,
    WorkflowInterceptorClassInput,
    WorkflowOutboundInterceptor,
    WorkflowRunner,
)
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner
from tests.helpers.deepagents import count_scheduled_activities

with workflow.unsafe.imports_passed_through():
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import tool


@activity.defn
async def echo_id(message_id: str | None) -> str | None:
    return message_id


async def check_generated_id() -> None:
    message = HumanMessage(content="Created in Workflow code")
    if HumanMessage.model_fields["id"].default_factory is not None:
        assert message.id and message.id.startswith("lc_")
    recorded = await workflow.execute_activity(
        echo_id, message.id, start_to_close_timeout=timedelta(seconds=5)
    )
    assert message.id == recorded


class CreateMessageOnInit(WorkflowInboundInterceptor):
    message: HumanMessage | None = None

    def init(self, outbound: WorkflowOutboundInterceptor) -> None:
        self.message = HumanMessage(content="Created during initialization")
        super().init(outbound)

    async def execute_workflow(self, input: ExecuteWorkflowInput) -> Any:
        assert self.message is not None and self.message.id is None
        return await super().execute_workflow(input)


class InitInterceptor(Interceptor):
    def workflow_interceptor_class(
        self, input: WorkflowInterceptorClassInput
    ) -> type[WorkflowInboundInterceptor]:
        return CreateMessageOnInit


@workflow.defn
class ValidatedMessageUpdate:
    finished = False

    @workflow.run
    async def run(self) -> None:
        await workflow.wait_condition(lambda: self.finished)

    @workflow.update
    async def accept(self, message: HumanMessage) -> None:
        assert message.id is None
        await check_generated_id()
        self.finished = True

    @accept.validator
    def validate_accept(self, message: HumanMessage) -> None:
        assert message.id is None


async def test_validated_update_replays_and_interceptor_init_uses_legacy_defaults(
    env: WorkflowEnvironment,
) -> None:
    queue = f"message-update-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[ValidatedMessageUpdate],
        activities=[echo_id],
        interceptors=[InitInterceptor()],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            ValidatedMessageUpdate.run, id=queue, task_queue=queue
        )
        # A dict on the wire leaves the missing field for typed decoding.
        await handle.execute_update("accept", {"content": "no id"})
        await handle.result()
    await Replayer(
        workflows=[ValidatedMessageUpdate],
        interceptors=[InitInterceptor()],
        plugins=[plugin],
    ).replay_workflow(await handle.fetch_history())


@workflow.defn(sandboxed=False)
class UnsandboxedMessageIDs:
    @workflow.run
    async def run(self) -> None:
        await check_generated_id()


async def test_unsandboxed_message_id_replays(env: WorkflowEnvironment) -> None:
    queue = f"unsandboxed-message-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin()
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[UnsandboxedMessageIDs],
        activities=[echo_id],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            UnsandboxedMessageIDs.run, id=queue, task_queue=queue
        )
        await handle.result()
    await Replayer(workflows=[UnsandboxedMessageIDs], plugins=[plugin]).replay_workflow(
        await handle.fetch_history()
    )


@tool
def message_tool(message: HumanMessage) -> str:
    """Return the message text."""
    return str(message.content)


def tool_id_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return schema["function"]["parameters"]["properties"]["message"]["properties"]["id"]


@workflow.defn
class LegacySharedToolSchema:
    @workflow.run
    async def run(self, carried_cache: dict[str, Any]) -> str:
        _serde.set_result_cache(carried_cache)
        bound = TemporalModel(model="fake:cached").bind_tools([message_tool])
        reply = await bound.ainvoke([HumanMessage(content="prompt", id="request")])
        return str(reply.content)


async def test_legacy_replay_uses_schema_even_after_host_populates_cache(
    env: WorkflowEnvironment,
) -> None:
    host_schema = _serde.tool_to_schema(message_tool)
    if HumanMessage.model_fields["id"].default_factory is not None:
        assert "default" not in tool_id_schema(host_schema)
    legacy_schema = deepcopy(host_schema)
    tool_id_schema(legacy_schema)["default"] = None
    key = _serde.cache_key(
        "model",
        "fake:cached",
        [
            _serde.dump_messages([HumanMessage(content="prompt", id="request")]),
            [legacy_schema],
        ],
    )
    carried_cache = {key: _serde.dump_object(AIMessage(content="cached", id="reply"))}
    queue = f"shared-tool-schema-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin(
        passthrough_modules=[__name__], model_provider=lambda _: FakeModel(["uncached"])
    )
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[LegacySharedToolSchema],
        plugins=[plugin],
        patch_activation_callback=lambda patch: (
            patch.patch_id not in {MESSAGE_IDS_PATCH, "deepagents.retire-result-cache"}
        ),
    ):
        handle = await env.client.start_workflow(
            LegacySharedToolSchema.run, carried_cache, id=queue, task_queue=queue
        )
        assert await handle.result() == "cached"
    assert not (await count_scheduled_activities(handle))["deepagents.invoke_model"]
    await Replayer(
        workflows=[LegacySharedToolSchema], plugins=[plugin]
    ).replay_workflow(await handle.fetch_history())
    assert _serde.tool_to_schema(message_tool) == host_schema


class RecordedReplyModel(FakeModel):
    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage(content="Recorded reply", id="lc_recorded")


@workflow.defn
class RecordedReplyID:
    @workflow.run
    async def run(self) -> str | None:
        reply = await TemporalModel(model="fake:recorded").ainvoke("Hello")
        assert reply.id == "lc_recorded"
        return reply.id


async def test_legacy_run_keeps_recorded_model_reply_id(
    env: WorkflowEnvironment,
) -> None:
    queue = f"recorded-reply-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin(
        model_provider=lambda _: RecordedReplyModel(responses=["unused"])
    )
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[RecordedReplyID],
        plugins=[plugin],
        patch_activation_callback=lambda patch: patch.patch_id != MESSAGE_IDS_PATCH,
    ):
        handle = await env.client.start_workflow(
            RecordedReplyID.run, id=queue, task_queue=queue
        )
        assert await handle.result() == "lc_recorded"
    await Replayer(workflows=[RecordedReplyID], plugins=[plugin]).replay_workflow(
        await handle.fetch_history()
    )


def test_later_plugins_can_configure_the_sandbox() -> None:
    def configure_sandbox(runner: WorkflowRunner | None) -> WorkflowRunner:
        assert isinstance(runner, SandboxedWorkflowRunner)
        return replace(
            runner,
            restrictions=runner.restrictions.with_passthrough_modules("opentelemetry"),
        )

    replayer = Replayer(
        workflows=[ValidatedMessageUpdate],
        plugins=[
            DeepAgentsPlugin(),
            SimplePlugin("configure-sandbox", workflow_runner=configure_sandbox),
        ],
    )
    runner = replayer.config(active_config=True).get("workflow_runner")
    assert isinstance(runner, SandboxedWorkflowRunner)
    assert "opentelemetry" in runner.restrictions.passthrough_modules
