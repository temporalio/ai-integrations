"""Keep LangChain 1.9 message defaults replay-safe inside Deep Agents workflows.

LangChain 1.9 allocates an ID in BaseMessage's default factory and ignores
automatic IDs in message equality. Before this change, an absent ID was None
and its JSON schema advertised that default. Those details affect graph state,
tool schemas and the cache keys in older histories.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property, wraps
from random import Random
from threading import Lock
from types import FrameType, MethodType
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import UUID
from weakref import WeakSet

from temporalio import workflow
from temporalio.api.common.v1 import Payload
from temporalio.bridge.proto.workflow_activation import WorkflowActivation
from temporalio.bridge.proto.workflow_completion import WorkflowActivationCompletion
from temporalio.converter import (
    PayloadConverter,
    SerializationContext,
    StorageDriverStoreContext,
    WithSerializationContext,
)
from temporalio.worker import WorkflowInstance, WorkflowInstanceDetails, WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage
    from pydantic_core.core_schema import WithDefaultSchema

MESSAGE_IDS_PATCH = "deepagents.langchain-message-ids"
SHARED_MESSAGE_IDS_PATCH = "deepagents.shared-message-ids"
SHARED_REDUCER_IDS_PATCH = "deepagents.shared-reducer-ids"


def _is_importing() -> bool:
    # Lazy module execution can run on the Workflow thread, even when it is
    # loading a shared passthrough module. Check the Python loader so both
    # ordinary imports and importlib.import_module are covered on either runner.
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        if (
            frame.f_code.co_name in {"_load_unlocked", "_exec"}
            and frame.f_globals.get("__name__") == "importlib._bootstrap"
        ):
            return True
        frame = frame.f_back
    return False


class _MessageContext:
    def __init__(self, legacy_langchain_core_1_9: bool) -> None:
        self.in_activation = False
        self.legacy_langchain_core_1_9 = legacy_langchain_core_1_9
        self._use_generated_ids: bool | None = None
        self._shared_ids_patched: bool | None = None
        self.generated_ids: set[str] = set()
        self._random: Random | None = None
        self._reducer_random: Random | None = None
        self._reducer_ids: dict[int, tuple[BaseMessage, str]] = {}

    def _can_use_workflow_state(self) -> bool:
        return (
            self.in_activation
            and workflow.in_workflow()
            and not _decoding_payloads.get()
            and not workflow.unsafe.is_read_only()
            and not _is_importing()
        )

    def uses_generated_ids(self, *, decide: bool = True) -> bool:
        if (
            decide
            and self._use_generated_ids is None
            and self._can_use_workflow_state()
        ):
            self._use_generated_ids = workflow.patched(MESSAGE_IDS_PATCH)
        return self._use_generated_ids is True

    def uses_core_1_9(self, *, decide: bool = True) -> bool:
        return self.uses_generated_ids(decide=decide) or self.legacy_langchain_core_1_9

    def hides_host_ids(self) -> bool:
        if self._shared_ids_patched is None and self._can_use_workflow_state():
            self._shared_ids_patched = workflow.patched(SHARED_MESSAGE_IDS_PATCH)
        # Before Workflow execution can check the patch, use the same absent ID
        # as a message created during a sandbox import.
        return self._shared_ids_patched is not False or not self.uses_core_1_9(
            decide=False
        )

    def new_id(self) -> str | None:
        # Imports, payload decoding, Queries and validators leave the stream alone.
        if not self._can_use_workflow_state() or not self.uses_core_1_9():
            return None
        if self._random is None:
            self._random = workflow.new_random(MESSAGE_IDS_PATCH)
        message_id = f"lc_{UUID(int=self._random.getrandbits(128), version=4)}"
        self.generated_ids.add(message_id)
        return message_id

    def copy_for_reducer(self, message: BaseMessage) -> BaseMessage:
        if not self._can_use_workflow_state():
            return message.model_copy(update={"id": None})
        if not workflow.patched(SHARED_REDUCER_IDS_PATCH):
            return message

        # Keep the source alive so its identity can be reused for either side of
        # a merge. Only the Workflow-local copy carries the assigned ID.
        key = id(message)
        if key not in self._reducer_ids:
            if self._reducer_random is None:
                self._reducer_random = workflow.new_random(SHARED_REDUCER_IDS_PATCH)
            message_id = str(UUID(int=self._reducer_random.getrandbits(128), version=4))
            self._reducer_ids[key] = (message, message_id)
        return message.model_copy(update={"id": self._reducer_ids[key][1]})


_message_context: ContextVar[_MessageContext | None] = ContextVar(
    "deepagents_message_context", default=None
)
_decoding_payloads: ContextVar[bool] = ContextVar(
    "deepagents_decoding_payloads", default=False
)
_install_lock = Lock()
_installed = False


def uses_native_legacy_reply_ids() -> bool:
    """Whether to let Core 1.9 rewrite IDs for an unmarked Core 1.9 run."""
    context = _message_context.get()
    # Decide before the model Activity in both modes so a marked history can
    # replay with either setting, even when the prompt has an explicit ID.
    return (
        context is not None
        and not context.uses_generated_ids()
        and context.legacy_langchain_core_1_9
    )


def missing_model_reply_id(legacy_id: str | None) -> str | None:
    """Fill a missing reply ID using the Workflow's active ID policy."""
    context = _message_context.get()
    if context is None:
        return None
    if context.uses_generated_ids():
        return context.new_id()
    return legacy_id


def normalize_legacy_message_id(message: BaseMessage) -> BaseMessage:
    """Restore the pre-1.9 ID default on a host-created message."""
    context = _message_context.get()
    if (
        context is not None
        and object.__getattribute__(message, "id") is not None
        and "id" not in message.model_fields_set
        and not context.uses_core_1_9()
    ):
        # The host assigned the ID through the default factory. Leave explicit
        # and deserialized IDs alone, including those with an lc_ prefix.
        return message.model_copy(update={"id": None})
    return message


def _install_message_hooks() -> None:
    global _installed
    with _install_lock:
        if _installed:
            return

        from langchain_core.messages import base
        from langchain_core.utils import utils
        from langgraph.graph import (  # pyright: ignore[reportMissingTypeStubs]
            message as graph_message,
        )
        from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue

        message_class = base.BaseMessage
        id_factory = message_class.model_fields["id"].default_factory
        factory_code = getattr(id_factory, "__code__", None)
        original_ensure_id = getattr(utils, "ensure_id", None)
        # The 1.9 default factory looks up ensure_id on the message module at
        # call time. Existing Pydantic models already hold the factory itself.
        if (
            not callable(original_ensure_id)
            or getattr(base, "ensure_id", None) is not original_ensure_id
            or getattr(id_factory, "__globals__", None) is not vars(base)
            or factory_code is None
            or "ensure_id" not in factory_code.co_names
        ):
            raise RuntimeError(
                "DeepAgentsPlugin cannot adapt this LangChain message ID factory "
                "for workflow replay. Use a supported LangChain Core release."
            )

        ensure_id = cast(Callable[[str | None], str], original_ensure_id)
        original_getattribute = message_class.__getattribute__
        original_iter = message_class.__iter__
        original_eq = message_class.__eq__
        original_default_schema = GenerateJsonSchema.default_schema
        original_chunk_to_message = graph_message.message_chunk_to_message

        def message_id(value: str | None) -> str | None:
            context = _message_context.get()
            if context is None or value is not None:
                return ensure_id(value)
            return context.new_id()

        def has_implicit_id(message: BaseMessage) -> bool:
            return (
                "id" not in message.model_fields_set
                and type(message).model_fields["id"].default_factory is id_factory
            )

        def message_getattribute(message: BaseMessage, name: str) -> Any:
            value = original_getattribute(message, name)
            if name != "id" or (context := _message_context.get()) is None:
                return value
            if (
                has_implicit_id(message)
                and (
                    value is None
                    or (value.startswith("lc_") and value not in context.generated_ids)
                )
                and context.hides_host_ids()
            ):
                # Check the patch for both a cold import (None) and a warm one
                # (a host-generated ID). Keep the shared instance untouched.
                return None
            return value

        def reducer_chunk_to_message(message: BaseMessage) -> BaseMessage:
            context = _message_context.get()
            if context is not None and has_implicit_id(message) and message.id is None:
                message = context.copy_for_reducer(message)
            return original_chunk_to_message(message)

        def message_iter(message: BaseMessage) -> Iterator[tuple[str, Any]]:
            if _message_context.get() is None:
                yield from original_iter(message)
                return
            # LangChain uses iteration to decide which fields to serialize.
            for key, value in original_iter(message):
                yield key, message.id if key == "id" else value

        def without_hidden_id(message: BaseMessage) -> BaseMessage:
            # Pydantic equality compares stored field values directly.
            if original_getattribute(message, "id") is not None and message.id is None:
                return message.model_copy(update={"id": None})
            return message

        def message_eq(message: Any, other: object) -> Any:
            context = _message_context.get()
            if context is not None and not context.uses_core_1_9():
                message = normalize_legacy_message_id(message)
                if isinstance(other, message_class):
                    other = normalize_legacy_message_id(other)
                return super(message_class, message).__eq__(other)
            if context is not None and isinstance(other, message_class):
                message = without_hidden_id(message)
                other = without_hidden_id(other)
            return original_eq(message, other)

        def default_schema(
            generator: GenerateJsonSchema, schema: WithDefaultSchema
        ) -> JsonSchemaValue:
            result = original_default_schema(generator, schema)
            if schema.get("default_factory") is id_factory:
                context = _message_context.get()
                if context is not None and not context.uses_core_1_9():
                    result = {**result, "default": None}
            return result

        setattr(base, "ensure_id", message_id)
        setattr(message_class, "__getattribute__", message_getattribute)
        setattr(message_class, "__iter__", message_iter)
        setattr(message_class, "__eq__", message_eq)
        setattr(GenerateJsonSchema, "default_schema", default_schema)
        # LangGraph calls this helper before assigning missing IDs in place.
        # Rebind it here so already-imported reducers use it as well.
        setattr(graph_message, "message_chunk_to_message", reducer_chunk_to_message)
        _install_tool_schema_hook()
        _installed = True


def _install_tool_schema_hook() -> None:
    from langchain_core.tools import BaseTool
    from pydantic import BaseModel

    original = cast(property, BaseTool.tool_call_schema).fget
    assert original is not None
    wrapped: WeakSet[type[BaseModel]] = WeakSet()
    lock = Lock()

    @wraps(original)
    def tool_call_schema(tool: BaseTool) -> Any:
        schema = original(tool)
        if (
            _message_context.get() is None
            or not isinstance(schema, type)
            or not issubclass(schema, BaseModel)
        ):
            return schema
        with lock:
            if schema not in wrapped:
                # LangChain only uses its shared per-class cache for calls with
                # no arguments. Legacy schema generation must bypass both reads
                # and writes, even on a schema already used outside a Workflow.
                generate = cast(MethodType, schema.model_json_schema).__func__

                def model_json_schema(
                    cls: type[BaseModel], *args: Any, **kwargs: Any
                ) -> Any:
                    context = _message_context.get()
                    if (
                        not args
                        and not kwargs
                        and context is not None
                        and not context.uses_generated_ids(decide=False)
                    ):
                        # An undecided policy first reaches the patch at the
                        # message field, so tools without messages add no marker.
                        return generate(cls, by_alias=True)
                    return generate(cls, *args, **kwargs)

                setattr(schema, "model_json_schema", classmethod(model_json_schema))
                wrapped.add(schema)
        return schema

    setattr(BaseTool, "tool_call_schema", property(tool_call_schema))


@contextmanager
def _message_scope(context: _MessageContext) -> Generator[None]:
    token = _message_context.set(context)
    try:
        yield
    finally:
        _message_context.reset(token)


def message_workflow_runner(
    runner: WorkflowRunner, *, legacy_langchain_core_1_9: bool
) -> WorkflowRunner:
    """Adapt automatic message IDs and keep the native legacy implementation."""
    from langchain_core.load.serializable import Serializable
    from langchain_core.messages import BaseMessage

    id_field = BaseMessage.model_fields["id"]
    if (
        id_field.default_factory is None
        and id_field.default is None
        and BaseMessage.__eq__ is Serializable.__eq__
    ):
        if legacy_langchain_core_1_9:
            raise ValueError(
                "legacy_langchain_core_1_9 requires a LangChain Core version "
                "with automatic message IDs."
            )
        return runner
    if isinstance(runner, (_MessageWorkflowRunner, _MessageSandboxedWorkflowRunner)):
        return runner
    _install_message_hooks()
    if isinstance(runner, SandboxedWorkflowRunner):
        return _MessageSandboxedWorkflowRunner(
            restrictions=runner.restrictions,
            runner_class=runner.runner_class,
            sandbox_runner=runner,
            legacy_langchain_core_1_9=legacy_langchain_core_1_9,
        )
    return _MessageWorkflowRunner(runner, legacy_langchain_core_1_9)


class _MessageWorkflowRunner(WorkflowRunner):
    """Scope the message hooks to workflow imports and activations on this runner."""

    def __init__(self, runner: WorkflowRunner, legacy_langchain_core_1_9: bool) -> None:
        self._runner = runner
        self._legacy_langchain_core_1_9 = legacy_langchain_core_1_9

    def prepare_workflow(self, defn: Any) -> None:
        """Validate imports with the same message defaults as at run start."""
        with _message_scope(_MessageContext(self._legacy_langchain_core_1_9)):
            self._runner.prepare_workflow(defn)

    def create_instance(self, det: WorkflowInstanceDetails) -> WorkflowInstance:
        """Preserve the message context across activations of this instance."""
        context = _MessageContext(self._legacy_langchain_core_1_9)
        updated = replace(
            det,
            payload_converter_factory=lambda: _MessagePayloadConverter(
                det.payload_converter_factory()
            ),
        )
        with _message_scope(context):
            instance = self._runner.create_instance(updated)
        return _MessageWorkflowInstance(instance, context)

    def set_worker_level_failure_exception_types(
        self, types: Sequence[type[BaseException]]
    ) -> None:
        """Forward workflow failure type configuration to the runner."""
        self._runner.set_worker_level_failure_exception_types(types)


@dataclass(frozen=True)
class _MessageSandboxedWorkflowRunner(SandboxedWorkflowRunner):
    sandbox_runner: SandboxedWorkflowRunner = field(kw_only=True)
    legacy_langchain_core_1_9: bool = field(kw_only=True)

    @cached_property
    def _runner(self) -> _MessageWorkflowRunner:
        # Plugins and SDK debug mode can replace the sandbox configuration.
        # Apply their final settings to the caller's original runner.
        return _MessageWorkflowRunner(
            replace(
                self.sandbox_runner,
                restrictions=self.restrictions,
                runner_class=self.runner_class,
            ),
            self.legacy_langchain_core_1_9,
        )

    def prepare_workflow(self, defn: Any) -> None:
        self._runner.prepare_workflow(defn)

    def create_instance(self, det: WorkflowInstanceDetails) -> WorkflowInstance:
        return self._runner.create_instance(det)

    def set_worker_level_failure_exception_types(
        self, types: Sequence[type[BaseException]]
    ) -> None:
        self._runner.set_worker_level_failure_exception_types(types)


class _MessageWorkflowInstance(WorkflowInstance):
    def __init__(self, instance: WorkflowInstance, context: _MessageContext) -> None:
        self._instance = instance
        self._context = context

    def activate(self, act: WorkflowActivation) -> WorkflowActivationCompletion:
        with _message_scope(self._context):
            self._context.in_activation = True
            try:
                return self._instance.activate(act)
            finally:
                self._context.in_activation = False

    def get_serialization_context(
        self, command_info: Any
    ) -> SerializationContext | None:
        return self._instance.get_serialization_context(command_info)

    def get_external_store_context(
        self, command_info: Any
    ) -> StorageDriverStoreContext:
        return self._instance.get_external_store_context(command_info)

    def get_info(self) -> workflow.Info:
        return self._instance.get_info()

    def get_thread_id(self) -> int | None:
        return self._instance.get_thread_id()


class _MessagePayloadConverter(PayloadConverter, WithSerializationContext):
    """Use the configured converter and keep omitted IDs absent during decoding."""

    def __init__(self, converter: PayloadConverter) -> None:
        self._converter = converter

    def from_payloads(
        self, payloads: Sequence[Payload], type_hints: list[type] | None = None
    ) -> list[Any]:
        # An Update with a validator decodes twice live and once on replay.
        # Decode without allocating an ID or consuming the Workflow RNG.
        token = _decoding_payloads.set(True)
        try:
            return self._converter.from_payloads(payloads, type_hints)
        finally:
            _decoding_payloads.reset(token)

    def to_payloads(self, values: Sequence[Any]) -> list[Payload]:
        return self._converter.to_payloads(values)

    def with_context(self, context: SerializationContext) -> Self:
        if isinstance(self._converter, WithSerializationContext):
            converter = self._converter.with_context(context)
            if converter is not self._converter:
                return type(self)(converter)
        return self
