"""Keep LangChain 1.9 message defaults replay-safe inside Deep Agents workflows.

LangChain 1.9 allocates an ID in BaseMessage's default factory and ignores
automatic IDs in message equality. Before this change, an absent ID was None
and its JSON schema advertised that default. Those details affect graph state,
tool schemas and the cache keys in older histories.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from random import Random
from threading import Lock
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from temporalio import workflow
from temporalio.bridge.proto.workflow_activation import WorkflowActivation
from temporalio.bridge.proto.workflow_completion import WorkflowActivationCompletion
from temporalio.converter import SerializationContext, StorageDriverStoreContext
from temporalio.worker import WorkflowInstance, WorkflowInstanceDetails, WorkflowRunner

if TYPE_CHECKING:
    from pydantic_core.core_schema import WithDefaultSchema

MESSAGE_IDS_PATCH = "deepagents.langchain-message-ids"


class _MessageContext:
    def __init__(self) -> None:
        self._use_generated_ids: bool | None = None
        self._random: Random | None = None

    def uses_generated_ids(self) -> bool:
        if (
            self._use_generated_ids is None
            and workflow.in_workflow()
            and not workflow.unsafe.is_read_only()
        ):
            self._use_generated_ids = workflow.patched(MESSAGE_IDS_PATCH)
        return self._use_generated_ids is True

    def new_id(self) -> str | None:
        # Payload decoding can run before the workflow loop is entered. Missing
        # IDs in historical inputs stay absent. Queries and validators also
        # leave the workflow's random stream alone.
        if (
            not workflow.in_workflow()
            or workflow.unsafe.is_read_only()
            or not self.uses_generated_ids()
        ):
            return None
        if self._random is None:
            self._random = workflow.new_random(MESSAGE_IDS_PATCH)
        return f"lc_{UUID(int=self._random.getrandbits(128), version=4)}"


_message_context: ContextVar[_MessageContext | None] = ContextVar(
    "deepagents_message_context", default=None
)
_install_lock = Lock()
_installed = False


def _install_message_hooks() -> None:
    global _installed
    with _install_lock:
        if _installed:
            return

        from langchain_core.messages import base
        from langchain_core.utils import utils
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
        original_eq = message_class.__eq__
        original_default_schema = GenerateJsonSchema.default_schema

        def message_id(value: str | None) -> str | None:
            context = _message_context.get()
            if context is None or value is not None:
                return ensure_id(value)
            return context.new_id()

        def message_eq(message: Any, other: object) -> Any:
            context = _message_context.get()
            if context is not None and not context.uses_generated_ids():
                return super(message_class, message).__eq__(other)
            return original_eq(message, other)

        def default_schema(
            generator: GenerateJsonSchema, schema: WithDefaultSchema
        ) -> JsonSchemaValue:
            result = original_default_schema(generator, schema)
            if schema.get("default_factory") is id_factory:
                context = _message_context.get()
                if context is not None and not context.uses_generated_ids():
                    result = {**result, "default": None}
            return result

        setattr(base, "ensure_id", message_id)
        setattr(message_class, "__eq__", message_eq)
        setattr(GenerateJsonSchema, "default_schema", default_schema)
        _installed = True


@contextmanager
def _message_scope(context: _MessageContext) -> Generator[None]:
    token = _message_context.set(context)
    try:
        yield
    finally:
        _message_context.reset(token)


def message_workflow_runner(runner: WorkflowRunner) -> WorkflowRunner:
    """Adapt automatic message IDs and keep the native legacy implementation."""
    from langchain_core.load.serializable import Serializable
    from langchain_core.messages import BaseMessage

    id_field = BaseMessage.model_fields["id"]
    if (
        id_field.default_factory is None
        and id_field.default is None
        and BaseMessage.__eq__ is Serializable.__eq__
    ):
        return runner
    return _MessageWorkflowRunner(runner)


class _MessageWorkflowRunner(WorkflowRunner):
    """Scope the message hooks to workflow imports and activations on this runner."""

    def __init__(self, runner: WorkflowRunner) -> None:
        """Install the hooks and wrap the caller's runner."""
        _install_message_hooks()
        self._runner = runner

    def prepare_workflow(self, defn: Any) -> None:
        """Validate imports with the same message defaults as at run start."""
        with _message_scope(_MessageContext()):
            self._runner.prepare_workflow(defn)

    def create_instance(self, det: WorkflowInstanceDetails) -> WorkflowInstance:
        """Preserve the message context across activations of this instance."""
        context = _MessageContext()
        with _message_scope(context):
            instance = self._runner.create_instance(det)
        return _MessageWorkflowInstance(instance, context)

    def set_worker_level_failure_exception_types(
        self, types: Sequence[type[BaseException]]
    ) -> None:
        """Forward workflow failure type configuration to the runner."""
        self._runner.set_worker_level_failure_exception_types(types)


class _MessageWorkflowInstance(WorkflowInstance):
    def __init__(self, instance: WorkflowInstance, context: _MessageContext) -> None:
        self._instance = instance
        self._context = context

    def activate(self, act: WorkflowActivation) -> WorkflowActivationCompletion:
        with _message_scope(self._context):
            return self._instance.activate(act)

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
