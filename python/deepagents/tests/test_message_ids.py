"""Message IDs and tool schemas remain consistent across replay."""

from __future__ import annotations

import sys
import uuid
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from importlib import import_module
from typing import Any

import pytest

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
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import tool
    from langgraph.graph import add_messages  # pyright: ignore[reportMissingTypeStubs]


_requires_automatic_message_ids = pytest.mark.skipif(
    HumanMessage.model_fields["id"].default_factory is None,
    reason="requires LangChain Core's automatic message ID factory",
)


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


@workflow.defn
class LazyImportMessageIDs:
    @workflow.run
    async def run(self) -> None:
        from tests.helpers.lazy_message_prompt import EXPLICIT_PROMPT, PROMPT

        assert PROMPT.content == "Module prompt"
        if PROMPT.id is None:
            await workflow.sleep(0.001)
        assert EXPLICIT_PROMPT.id == "lc_explicit"
        assert PROMPT == HumanMessage(content=PROMPT.content, id=None)
        assert "id" not in _serde.dump_messages([PROMPT])[0]["kwargs"]
        await check_generated_id()
        # The same prompt can arrive on either side of the reducer. It should
        # keep its graph ID when merged again without modifying the shared object.
        merged = add_messages(PROMPT, EXPLICIT_PROMPT)
        assert isinstance(merged, list) and len(merged) == 2
        updated = add_messages(merged, PROMPT)
        assert isinstance(updated, list) and len(updated) == 2
        reduced_prompt = updated[0]
        assert isinstance(reduced_prompt, HumanMessage)
        assert PROMPT.id is None
        recorded = await workflow.execute_activity(
            echo_id, reduced_prompt.id, start_to_close_timeout=timedelta(seconds=5)
        )
        assert recorded is not None and recorded == reduced_prompt.id


@_requires_automatic_message_ids
@pytest.mark.parametrize("warm_worker", [False, True])
async def test_message_ids_replay_across_passthrough_import_orders(
    env: WorkflowEnvironment, monkeypatch: pytest.MonkeyPatch, warm_worker: bool
) -> None:
    module = "tests.helpers.lazy_message_prompt"
    package = import_module("tests.helpers")
    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.delattr(package, "lazy_message_prompt", raising=False)
    host_prompt = import_module(module).PROMPT if warm_worker else None
    plugin = DeepAgentsPlugin(passthrough_modules=[module])
    queue = f"lazy-message-{uuid.uuid4()}"
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[LazyImportMessageIDs],
        activities=[echo_id],
        plugins=[plugin],
    ):
        assert (module in sys.modules) == warm_worker
        handle = await env.client.start_workflow(
            LazyImportMessageIDs.run, id=queue, task_queue=queue
        )
        await handle.result()
    assert module in sys.modules
    history = await handle.fetch_history()
    replayer = Replayer(workflows=[LazyImportMessageIDs], plugins=[plugin])
    # Replay before clearing the import so a reducer mutation would carry over.
    await replayer.replay_workflow(history)
    del sys.modules[module]
    delattr(package, "lazy_message_prompt")
    if not warm_worker:
        host_prompt = import_module(module).PROMPT
    assert host_prompt is not None
    host_id = host_prompt.id
    assert host_id is not None
    await replayer.replay_workflow(history)
    assert host_prompt.id == host_id


@tool
def message_tool(message: HumanMessage) -> str:
    """Return the message text."""
    return str(message.content)


def tool_id_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return schema["function"]["parameters"]["properties"]["message"]["properties"]["id"]


_HOST_PROMPT = HumanMessage(content="module-level prompt")
_EXPLICIT_PROMPT = HumanMessage(content="explicit prompt", id="lc_explicit")


@workflow.defn
class LegacyHostMessageEquality:
    @workflow.run
    async def run(self) -> str | None:
        fresh = HumanMessage(content=_HOST_PROMPT.content)
        explicit = fresh.model_copy(update={"id": "lc_explicit"})
        if fresh == _HOST_PROMPT and _HOST_PROMPT == fresh and explicit != fresh:
            return await workflow.execute_activity(
                echo_id, "equal", start_to_close_timeout=timedelta(seconds=5)
            )
        return None


@_requires_automatic_message_ids
async def test_pre_1_9_replay_ignores_implicit_host_ids_in_comparisons(
    env: WorkflowEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = f"legacy-host-equality-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin(passthrough_modules=[__name__])
    host_id = _HOST_PROMPT.id
    assert host_id is not None
    with monkeypatch.context() as patch:
        # Record with the pre-1.9 host default, then replay with Core 1.9's ID.
        patch.setattr(
            sys.modules[__name__],
            "_HOST_PROMPT",
            _HOST_PROMPT.model_copy(update={"id": None}),
        )
        async with Worker(
            env.client,
            task_queue=queue,
            workflows=[LegacyHostMessageEquality],
            activities=[echo_id],
            plugins=[plugin],
            patch_activation_callback=lambda patch: patch.patch_id != MESSAGE_IDS_PATCH,
        ):
            handle = await env.client.start_workflow(
                LegacyHostMessageEquality.run, id=queue, task_queue=queue
            )
            assert await handle.result() == "equal"
    await Replayer(
        workflows=[LegacyHostMessageEquality], plugins=[plugin]
    ).replay_workflow(await handle.fetch_history())
    assert _HOST_PROMPT.id == host_id


@workflow.defn
class LegacySharedToolSchema:
    @workflow.run
    async def run(self, carried_cache: dict[str, Any]) -> str:
        _serde.set_result_cache(carried_cache)
        bound = TemporalModel(model="fake:cached").bind_tools([message_tool])
        reply = await bound.ainvoke([_HOST_PROMPT, _EXPLICIT_PROMPT])
        return str(reply.content)


async def test_legacy_cache_hit_with_host_prompt_and_cached_tool_schema(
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
            _serde.dump_messages(
                [_HOST_PROMPT.model_copy(update={"id": None}), _EXPLICIT_PROMPT]
            ),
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
    if HumanMessage.model_fields["id"].default_factory is not None:
        assert _HOST_PROMPT.id is not None
    assert _serde.tool_to_schema(message_tool) == host_schema


class RecordedReplyModel(FakeModel):
    reply_id: str | None

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage(content="Recorded reply", id=self.reply_id)


@workflow.defn
class RecordedReplyID:
    @workflow.run
    async def run(self) -> str | None:
        reply = await TemporalModel(model="fake:recorded").ainvoke(
            [HumanMessage(content="Hello", id=None)],
            config={"run_id": uuid.UUID(int=42)},
        )
        recorded = await workflow.execute_activity(
            echo_id, reply.id, start_to_close_timeout=timedelta(seconds=5)
        )
        assert reply.id == recorded
        return recorded


@pytest.mark.parametrize("recorded_id", ["lc_recorded", None])
async def test_legacy_model_reply_ids(
    env: WorkflowEnvironment, recorded_id: str | None
) -> None:
    queue = f"recorded-reply-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin(
        model_provider=lambda _: RecordedReplyModel(
            responses=["unused"], reply_id=recorded_id
        )
    )
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[RecordedReplyID],
        activities=[echo_id],
        plugins=[plugin],
        patch_activation_callback=lambda patch: patch.patch_id != MESSAGE_IDS_PATCH,
    ):
        handle = await env.client.start_workflow(
            RecordedReplyID.run, id=queue, task_queue=queue
        )
        assert await handle.result() == (
            recorded_id or f"lc_run--{uuid.UUID(int=42)}-0"
        )
    await Replayer(workflows=[RecordedReplyID], plugins=[plugin]).replay_workflow(
        await handle.fetch_history()
    )


@_requires_automatic_message_ids
async def test_unmarked_core_1_9_replay_rewrites_automatic_reply_ids(
    env: WorkflowEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = f"core-1-9-reply-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin(
        legacy_langchain_core_1_9=True,
        model_provider=lambda _: RecordedReplyModel(
            responses=["unused"], reply_id=f"lc_{uuid.uuid4()}"
        ),
    )
    with monkeypatch.context() as patch:
        # Record with the native LangChain generation path used by old Workers.
        patch.setattr(
            TemporalModel, "_agenerate_with_cache", BaseChatModel._agenerate_with_cache
        )
        async with Worker(
            env.client,
            task_queue=queue,
            workflows=[RecordedReplyID],
            activities=[echo_id],
            plugins=[plugin],
            patch_activation_callback=lambda patch: patch.patch_id != MESSAGE_IDS_PATCH,
        ):
            handle = await env.client.start_workflow(
                RecordedReplyID.run, id=queue, task_queue=queue
            )
            assert await handle.result() == f"lc_run--{uuid.UUID(int=42)}-0"
    await Replayer(workflows=[RecordedReplyID], plugins=[plugin]).replay_workflow(
        await handle.fetch_history()
    )


@_requires_automatic_message_ids
@pytest.mark.parametrize("recorded_id", ["lc_recorded", None])
async def test_patched_model_reply_ids_replay(
    env: WorkflowEnvironment, recorded_id: str | None
) -> None:
    queue = f"patched-reply-{uuid.uuid4()}"
    plugin = DeepAgentsPlugin(
        model_provider=lambda _: RecordedReplyModel(
            responses=["unused"], reply_id=recorded_id
        )
    )
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[RecordedReplyID],
        activities=[echo_id],
        plugins=[plugin],
    ):
        handle = await env.client.start_workflow(
            RecordedReplyID.run, id=queue, task_queue=queue
        )
        result = await handle.result()
        if recorded_id is None:
            assert result and result.startswith("lc_")
            assert uuid.UUID(result[3:]).version == 4
        else:
            assert result == recorded_id
    await Replayer(
        workflows=[RecordedReplyID],
        plugins=[DeepAgentsPlugin(legacy_langchain_core_1_9=True)],
    ).replay_workflow(await handle.fetch_history())


@workflow.defn
class Core19MessageEquality:
    @workflow.run
    async def run(self, ids: list[str]) -> str | None:
        first = HumanMessage(content="same text", id=ids[0])
        second = HumanMessage(content="same text", id=ids[1])
        if first == second:
            return await workflow.execute_activity(
                echo_id, "equal", start_to_close_timeout=timedelta(seconds=5)
            )
        return None


@_requires_automatic_message_ids
async def test_unmarked_core_1_9_history_keeps_automatic_id_equality(
    env: WorkflowEnvironment,
) -> None:
    queue = f"core-1-9-equality-{uuid.uuid4()}"
    # Record the history with Core's native comparison, before any ID patch.
    async with Worker(
        env.client,
        task_queue=queue,
        workflows=[Core19MessageEquality],
        activities=[echo_id],
    ):
        handle = await env.client.start_workflow(
            Core19MessageEquality.run,
            [f"lc_{uuid.uuid4()}", f"lc_{uuid.uuid4()}"],
            id=queue,
            task_queue=queue,
        )
        assert await handle.result() == "equal"
    await Replayer(
        workflows=[Core19MessageEquality],
        plugins=[DeepAgentsPlugin(legacy_langchain_core_1_9=True)],
    ).replay_workflow(await handle.fetch_history())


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
