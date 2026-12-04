"""Initialize Temporal OpenAI Agents overrides."""

import asyncio
import copy
import dataclasses
import importlib.metadata
import json
import threading
import types
import typing
import warnings
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta

import pydantic
import pydantic_core
from agents import (
    ModelProvider,
    ToolOutputFileContent,
    ToolOutputImage,
    ToolOutputText,
    set_trace_provider,
)
from agents.mcp import MCPServer
from agents.run import get_default_agent_runner, set_default_agent_runner
from agents.tracing import get_trace_provider
from agents.tracing.provider import DefaultTraceProvider

# construct_type is OpenAI's lenient (non-validating) model builder, the same
# one the SDK uses to parse live API responses. It is in a private module but
# has no public alias.
from openai._models import construct_type
from typing_extensions import NotRequired, Required, is_typeddict

import temporalio.api.common.v1
from temporalio.contrib.opentelemetry._tracer_provider import ReplaySafeTracerProvider
from temporalio.contrib.pydantic import (
    PydanticJSONPlainPayloadConverter,
    ToJsonOptions,
)
from temporalio.converter import (
    CompositePayloadConverter,
    DataConverter,
    DefaultPayloadConverter,
    JSONPlainPayloadConverter,
)
from temporalio.openai_agents._errors import AgentsWorkflowError
from temporalio.openai_agents._invoke_model_activity import ModelActivity
from temporalio.openai_agents._model_parameters import ModelActivityParameters
from temporalio.openai_agents._openai_runner import (
    TemporalOpenAIRunner,
)
from temporalio.openai_agents._temporal_trace_provider import (
    TemporalTraceProvider,
)
from temporalio.openai_agents._temporal_worker_env_ref import (
    AllowAllWorkerEnvVars,
    _snapshot_resolvable_env_vars,
)
from temporalio.openai_agents._trace_interceptor import (
    OpenAIAgentsContextPropagationInterceptor,
)
from temporalio.openai_agents._workflow_failure import ModelBehaviorErrorInterceptor
from temporalio.openai_agents.sandbox._on_host_sandbox_client_provider import (
    OnHostSandboxClientProvider,
)
from temporalio.plugin import SimplePlugin
from temporalio.worker import Worker, WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

if typing.TYPE_CHECKING:
    from temporalio.openai_agents import (
        SandboxClientProvider,
        StatefulMCPServerProvider,
        StatelessMCPServerProvider,
    )
    from temporalio.openai_agents._otel_trace_processor import (
        OTelTracingProcessorAdapter,
    )


_otel_trace_start_patch_lock = threading.RLock()
_otel_trace_start_patch_ref_count = 0
_otel_trace_start_instrumentor: typing.Any | None = None
_otel_trace_processor_adapter: "OTelTracingProcessorAdapter | None" = None


def _install_otel_instrumentation(tracer_provider: typing.Any) -> None:
    """Configure OpenInference while at least one tracing context is active."""
    global _otel_trace_start_instrumentor
    global _otel_trace_processor_adapter
    global _otel_trace_start_patch_ref_count

    from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
    from openinference.instrumentation.openai_agents._processor import (
        OpenInferenceTracingProcessor,
    )

    from ._otel_trace_processor import OTelTracingProcessorAdapter

    with _otel_trace_start_patch_lock:
        if _otel_trace_start_patch_ref_count == 0:
            _otel_trace_start_instrumentor = OpenAIAgentsInstrumentor()
            try:
                _otel_trace_start_instrumentor.instrument(
                    tracer_provider=tracer_provider
                )
                provider = typing.cast(DefaultTraceProvider, get_trace_provider())
                processors = [
                    processor
                    for processor in provider._multi_processor._processors
                    if isinstance(processor, OpenInferenceTracingProcessor)
                ]
                processor = next(
                    processor
                    for processor in processors
                    if not getattr(processor, "draining", False)
                )
                _otel_trace_processor_adapter = OTelTracingProcessorAdapter.install(
                    processor, [other for other in processors if other is not processor]
                )
            except BaseException:
                _otel_trace_start_instrumentor.uninstrument()
                _otel_trace_start_instrumentor = None
                raise
        _otel_trace_start_patch_ref_count += 1


def _uninstall_otel_instrumentation() -> None:
    """Tear down OpenInference after the final tracing context exits."""
    global _otel_trace_start_instrumentor
    global _otel_trace_processor_adapter
    global _otel_trace_start_patch_ref_count

    with _otel_trace_start_patch_lock:
        if _otel_trace_start_patch_ref_count == 0:
            raise RuntimeError("OpenInference instrumentation was not acquired")
        _otel_trace_start_patch_ref_count -= 1
        if _otel_trace_start_patch_ref_count == 0:
            try:
                if _otel_trace_processor_adapter is not None:
                    _otel_trace_processor_adapter.deactivate()
                if _otel_trace_start_instrumentor is not None:
                    _otel_trace_start_instrumentor.uninstrument()
            finally:
                _otel_trace_processor_adapter = None
                _otel_trace_start_instrumentor = None


@contextmanager
def _set_open_ai_agent_temporal_overrides(
    model_params: ModelActivityParameters,
    start_spans_in_replay: bool = False,
):
    previous_runner = get_default_agent_runner()
    previous_trace_provider = get_trace_provider()
    provider = TemporalTraceProvider(
        start_spans_in_replay=start_spans_in_replay,
    )

    try:
        set_default_agent_runner(TemporalOpenAIRunner(model_params))
        set_trace_provider(provider)
        yield provider
    finally:
        set_default_agent_runner(previous_runner)
        set_trace_provider(previous_trace_provider or DefaultTraceProvider())


def _lenient_construct(type_: typing.Any, value: typing.Any) -> typing.Any:
    """Build ``value`` into ``type_`` without enforcing required fields.

    OpenAI's ``construct_type`` handles its own response models, but not the
    ``TypedDict`` and ``agents`` dataclass layers that wrap them (e.g.
    ``ActivityModelInput`` and ``ModelResponse``). Walk those containers here,
    then delegate their leaves to ``construct_type``. ``include_extras``
    preserves the ``Annotated`` discriminators the unions rely on.
    """
    origin = typing.get_origin(type_)
    if origin in (Required, NotRequired):
        return _lenient_construct(typing.get_args(type_)[0], value)
    if is_typeddict(type_) and isinstance(value, dict):
        hints = typing.get_type_hints(type_, include_extras=True)
        return {
            key: _lenient_construct(hints.get(key, object), item)
            for key, item in value.items()
        }
    if origin is list and isinstance(value, list):
        (item_type,) = typing.get_args(type_)
        return [_lenient_construct(item_type, item) for item in value]
    if (
        isinstance(type_, type)
        and dataclasses.is_dataclass(type_)
        and isinstance(value, dict)
    ):
        hints = typing.get_type_hints(type_, include_extras=True)
        return type_(
            **{
                field.name: _lenient_construct(
                    hints.get(field.name, object), value[field.name]
                )
                for field in dataclasses.fields(type_)
                if field.name in value
            }
        )
    if _holds_caller_class(type_):
        # construct_type returns these as decoded JSON.
        return _validated(type_, value)
    return construct_type(type_=type_, value=value)


def _is_union(type_: typing.Any) -> bool:
    origin = typing.get_origin(type_)
    return origin is typing.Union or origin is types.UnionType  # pyright: ignore[reportDeprecated]


def _is_openai_type(type_: typing.Any) -> bool:
    """Whether ``construct_type`` builds ``type_``: an openai class, or a union of them."""
    if typing.get_origin(type_) is typing.Annotated:
        return _is_openai_type(typing.get_args(type_)[0])
    if _is_union(type_):
        args = [arg for arg in typing.get_args(type_) if arg is not type(None)]
        return bool(args) and all(_is_openai_type(arg) for arg in args)
    return isinstance(type_, type) and type_.__module__.split(".")[0] == "openai"


def _holds_caller_class(type_: typing.Any) -> bool:
    """Whether ``type_`` is or holds a Pydantic model or dataclass that isn't openai's.

    Reads the schema Pydantic builds, so aliases, forward references and deferred
    models count.
    """

    def visit(node: typing.Any) -> bool:
        if isinstance(node, list):
            return any(visit(item) for item in node)
        if not isinstance(node, Mapping):
            return False
        if node.get("type") in ("model", "dataclass") and not _is_openai_type(
            node.get("cls")
        ):
            return True
        return any(visit(item) for item in node.values())

    return not _is_openai_type(type_) and visit(pydantic.TypeAdapter(type_).core_schema)


# The converter's encoder, as PydanticJSONPlainPayloadConverter builds it.
_ENCODER = pydantic_core.SchemaSerializer(
    pydantic_core.core_schema.any_schema(), config={"ser_json_inf_nan": "constants"}
)


def _validated(type_: typing.Any, raw: typing.Any) -> typing.Any:
    """Validate ``raw`` as ``type_``; the result must encode back to ``raw``."""
    # Validators can change their input in place.
    expected = copy.deepcopy(raw)
    result = pydantic.TypeAdapter(type_).validate_python(raw)
    encoded = _ENCODER.to_json(result, by_alias=True, exclude_unset=True)
    if json.loads(encoded) != expected:
        raise ValueError("the decoded value does not encode back to the payload")
    return result


# The iterator type pydantic decodes ``Iterable`` fields to. It cannot be
# copied, and pydantic_core does not export it.
_DecodedIterator: type[Iterable[typing.Any]] = type(
    pydantic.TypeAdapter(Iterable[typing.Any]).validate_python(())
)


_UNSET = object()


def _list_decoded_iterators(value: typing.Any) -> typing.Any:
    """Replace decoded iterators in ``value`` with lists, in place, and return it."""
    if isinstance(value, _DecodedIterator):
        return [_list_decoded_iterators(item) for item in value]
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _list_decoded_iterators(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _list_decoded_iterators(item)
    elif isinstance(value, pydantic.BaseModel):
        for name in type(value).model_fields:
            # Skip validate_assignment, which would decode the list again.
            object.__setattr__(
                value, name, _list_decoded_iterators(getattr(value, name))
            )
        if value.__pydantic_extra__:
            _list_decoded_iterators(value.__pydantic_extra__)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            # Pydantic leaves an init=False field unset.
            item = getattr(value, field.name, _UNSET)
            if item is _UNSET:
                continue
            # Also works for frozen dataclasses.
            object.__setattr__(value, field.name, _list_decoded_iterators(item))
    return value


_TOOL_OUTPUT_MODELS = (ToolOutputText, ToolOutputImage, ToolOutputFileContent)

# Payload metadata naming the tool output model a value was encoded from. With
# ``exclude_unset`` the data has no ``type``, so a file and an image that only have a
# ``file_id`` encode the same. Keeping the type out of the data leaves the payload,
# and the string form of the decoded value, as they were.
_TOOL_OUTPUT_TYPES = "openai-agents-tool-output-types"


def _tool_output_types(value: typing.Any) -> typing.Any:
    """Return the ``type`` of a tool output model, or of each item of a list or tuple.

    A list or tuple gets one entry per item, None for an item that isn't a tool output
    model. Returns None if ``value`` holds no tool output model.
    """
    if isinstance(value, _TOOL_OUTPUT_MODELS):
        return value.type
    if isinstance(value, (list, tuple)) and any(
        isinstance(item, _TOOL_OUTPUT_MODELS) for item in value
    ):
        return [
            item.type if isinstance(item, _TOOL_OUTPUT_MODELS) else None
            for item in value
        ]
    return None


class _ToolOutputDict(dict[str, typing.Any]):
    """A decoded tool output model: its fields, and the ``type`` its payload names.

    It prints as a plain dict, so a result sent as its string form reads as before.
    """

    def __init__(self, fields: dict[str, typing.Any], tool_output_type: str) -> None:
        super().__init__(fields)
        self.tool_output_type = tool_output_type


def _with_tool_output_types(value: typing.Any, types: typing.Any) -> typing.Any:
    """Mark the dicts of a decoded ``value`` that its payload names as tool outputs."""
    if isinstance(types, str):
        return _ToolOutputDict(value, types) if isinstance(value, dict) else value
    if isinstance(types, list) and isinstance(value, list) and len(value) == len(types):
        return [
            _ToolOutputDict(item, kind)
            if isinstance(kind, str) and isinstance(item, dict)
            else item
            for item, kind in zip(value, types)
        ]
    return value


class _OpenAIJSONPlainPayloadConverter(PydanticJSONPlainPayloadConverter):
    """Strict pydantic deserialization with a lenient fallback.

    OpenAI's response models can drift from live API payloads (e.g. a
    deprecated-but-required field the API has stopped sending). The SDK tolerates
    this when parsing responses, but strict ``validate_json`` on the workflow
    side does not, so fall back to lenient construction when validation fails.

    Pydantic decodes ``Iterable`` fields, such as an assistant message's
    ``content``, as one-shot iterators. The Agents SDK deep-copies run input
    and cannot copy them, and reading one empties it, so they are decoded as
    lists instead. ``_openai_types`` changes the openai item types so that
    pydantic builds lists itself; this walk covers the types it does not
    reach, such as classes built before the plugin was imported.
    """

    def to_payload(self, value: typing.Any) -> temporalio.api.common.v1.Payload | None:
        """See base class."""
        payload = super().to_payload(value)
        types = _tool_output_types(value)
        if payload is not None and types is not None:
            payload.metadata[_TOOL_OUTPUT_TYPES] = json.dumps(types).encode()
        return payload

    def from_payload(
        self,
        payload: temporalio.api.common.v1.Payload,
        type_hint: type | None = None,
    ) -> typing.Any:
        """See base class."""
        value = self._decode(payload, type_hint)
        types = payload.metadata.get(_TOOL_OUTPUT_TYPES)
        if type_hint is None and types:
            value = _with_tool_output_types(value, json.loads(types))
        return value

    def _decode(
        self,
        payload: temporalio.api.common.v1.Payload,
        type_hint: type | None,
    ) -> typing.Any:
        try:
            value = super().from_payload(payload, type_hint)
            try:
                return _list_decoded_iterators(value)
            except pydantic.ValidationError:
                # In JSON mode, pydantic decodes a string for
                # ``Union[str, Iterable[...]]``, such as a custom tool's output,
                # as an iterator over its characters. Python mode keeps the string.
                # JSON mode accepted everything else, so don't apply strict mode,
                # which rejects JSON strings for types such as datetime.
                value = self._adapter(type_hint).validate_python(
                    json.loads(payload.data), strict=False
                )
                return _list_decoded_iterators(value)
        except pydantic.ValidationError as e:
            if type_hint is None:
                raise
            try:
                value = _lenient_construct(type_hint, json.loads(payload.data))
            except (ValueError, TypeError):
                # A value this fallback can't build fails with the strict error.
                raise e from None
            return _list_decoded_iterators(value)

    def _adapter(self, type_hint: typing.Any) -> pydantic.TypeAdapter[typing.Any]:
        """Return the cached type adapter, as the base class does."""
        try:
            return self._type_adapter(type_hint)
        except TypeError:
            # An unhashable hint bypasses the cache; any other TypeError is real.
            try:
                hash(type_hint)
            except TypeError:
                return pydantic.TypeAdapter(type_hint)
            raise


class OpenAIPayloadConverter(CompositePayloadConverter):
    """PayloadConverter for OpenAI agents."""

    def __init__(self) -> None:
        """Initialize a payload converter."""
        json_payload_converter = _OpenAIJSONPlainPayloadConverter(
            ToJsonOptions(exclude_unset=True)
        )
        super().__init__(
            *(
                c
                if not isinstance(c, JSONPlainPayloadConverter)
                else json_payload_converter
                for c in DefaultPayloadConverter.default_encoding_payload_converters
            )
        )


def _data_converter(converter: DataConverter | None) -> DataConverter:
    if converter is None:
        return DataConverter(payload_converter_class=OpenAIPayloadConverter)
    elif converter.payload_converter_class is DefaultPayloadConverter:
        return dataclasses.replace(
            converter, payload_converter_class=OpenAIPayloadConverter
        )
    elif not issubclass(converter.payload_converter_class, OpenAIPayloadConverter):
        raise ValueError(
            "The payload converter must be of type OpenAIPayloadConverter."
        )
    return converter


class OpenAIAgentsPlugin(SimplePlugin):
    """Temporal plugin for integrating OpenAI agents with Temporal workflows.

    This plugin provides seamless integration between the OpenAI Agents SDK and
    Temporal workflows. It automatically configures the necessary interceptors,
    activities, and data converters to enable OpenAI agents to run within
    Temporal workflows with proper tracing and model execution.

    The plugin:
    1. Configures the Pydantic data converter for type-safe serialization
    2. Sets up tracing interceptors for OpenAI agent interactions
    3. Registers model execution activities
    4. Automatically registers MCP server activities and manages their lifecycles
    5. Registers sandbox activities, and runs a Worker for each
       ``OnHostSandboxClientProvider``
    6. Manages the OpenAI agent runtime overrides during worker execution

    Example:
        >>> from temporalio.client import Client
        >>> from temporalio.worker import Worker
        >>> from agents.mcp import MCPServerStreamableHttp
        >>> from temporalio.openai_agents import OpenAIAgentsPlugin, ModelActivityParameters
        >>> from datetime import timedelta
        >>>
        >>> # Configure model parameters
        >>> model_params = ModelActivityParameters(
        ...     start_to_close_timeout=timedelta(seconds=30),
        ...     retry_policy=RetryPolicy(maximum_attempts=3)
        ... )
        >>>
        >>> plugin = OpenAIAgentsPlugin(
        ...     model_params=model_params,
        ...     mcp_servers={"filesystem": lambda: MCPServerStreamableHttp(
        ...         name="filesystem", params={"url": "https://example.com/mcp"}
        ...     )}
        ... )
        >>>
        >>> # Use with client and worker
        >>> client = await Client.connect(
        ...     "localhost:7233",
        ...     plugins=[plugin]
        ... )
        >>> worker = Worker(
        ...     client,
        ...     task_queue="my-task-queue",
        ...     workflows=[MyWorkflow],
        ... )
    """

    def __init__(
        self,
        model_params: ModelActivityParameters | None = None,
        model_provider: ModelProvider | None = None,
        mcp_server_providers: Sequence[
            "StatelessMCPServerProvider | StatefulMCPServerProvider"
        ] = (),
        sandbox_clients: Sequence[
            "SandboxClientProvider | OnHostSandboxClientProvider"
        ] = (),
        register_activities: bool = True,
        add_temporal_spans: bool = True,
        use_otel_instrumentation: bool = False,
        resolvable_worker_env_vars: Collection[str] | AllowAllWorkerEnvVars = (),
        *,
        mcp_servers: Mapping[str, Callable[..., MCPServer]] | None = None,
        mcp_connection_idle_timeout: timedelta | None = timedelta(minutes=5),
    ) -> None:
        """Initialize the OpenAI agents plugin.

        Args:
            model_params: Configuration parameters for Temporal activity execution
                of model calls. If None, default parameters will be used.
            model_provider: Optional model provider for custom model implementations.
                Useful for testing or custom model integrations.
            mcp_server_providers: Legacy MCP server providers to register with the
                worker. Deprecated; use ``mcp_servers`` for new MCP v2
                integrations. A provider's server with a callable
                ``tool_filter``, a ``require_approval`` policy that can ask for
                approval, a ``tool_meta_resolver``, or a tool guardrail is
                rejected in every MCP operation; a static filter is applied.
            mcp_servers: Named OpenAI MCP server factories to register on the worker.
                Each factory may declare at most one positional parameter, which
                receives the workflow's ``factory_argument`` (``None`` when the
                workflow supplied none); a factory declaring more raises here. A
                parameterless factory's modern connection is cached between
                Activities. A factory called with a workflow ``factory_argument``
                always creates a fresh server for that Activity. A factory's server
                with a callable ``tool_filter``, a ``require_approval`` policy
                that can ask for approval, a ``tool_meta_resolver``, or a tool
                guardrail is rejected; pass those to
                ``workflow.temporal_mcp_server()``.
            mcp_connection_idle_timeout: How long an idle modern MCP connection
                remains cached. Defaults to five minutes. None disables idle
                eviction, and zero disables reuse.
            sandbox_clients: Sequence of named sandbox client providers to register
                on the worker.  Each provider pairs a unique name with a real
                ``BaseSandboxClient`` (e.g. ``DaytonaSandboxClient`` in a
                ``SandboxClientProvider``, ``DockerSandboxClient`` in an
                ``OnHostSandboxClientProvider``).  On the workflow side, use
                ``temporal_sandbox_client``
                with the matching name to target the correct backend. For each
                ``OnHostSandboxClientProvider``, the worker also runs an extra
                Worker on ``<Task Queue>/<name>@<worker_name>``, unless
                ``register_activities`` is false. It copies the worker's data
                converter, interceptors, Activity concurrency, Activity rate
                limits and graceful shutdown timeout, and runs no plugins.
                Warning: sandbox_clients is experimental and behavior may change in future versions.
                Use with caution in production environments.
            register_activities: Whether to register activities during the worker execution.
                This can be disabled on some workers to allow a separation of workflows and activities
                but should not be disabled on all workers, or agents will not be able to progress.
            add_temporal_spans: Whether to add temporal spans to traces
            use_otel_instrumentation: If set to true, enable open telemetry instrumentation.
                Warning: use_otel_instrumentation is experimental and behavior may change in future versions.
                Use with caution in production environments.
            resolvable_worker_env_vars: Names of the environment variables that
                ``temporal_worker_env_ref()`` and ``TemporalWorkerEnvValue`` may
                read on this worker. Names are matched exactly, with no globbing;
                pass ``AllowAllWorkerEnvVars()`` in place of the names to allow
                every variable.
                Warning: resolvable_worker_env_vars is experimental and behavior may change in future versions.
                Use with caution in production environments.

        """
        if model_params is None:
            model_params = ModelActivityParameters()

        # For the default provider, we provide a default start_to_close_timeout of 60 seconds.
        # Other providers will need to define their own.
        if (
            model_params.start_to_close_timeout is None
            and model_params.schedule_to_close_timeout is None
        ):
            if model_provider is None:
                model_params.start_to_close_timeout = timedelta(seconds=60)
            else:
                raise ValueError(
                    "When configuring a custom provider, the model activity must have start_to_close_timeout or schedule_to_close_timeout"
                )

        self._use_otel_instrumentation = use_otel_instrumentation
        if mcp_server_providers:
            warnings.warn(
                "mcp_server_providers is deprecated; use mcp_servers with "
                "workflow.temporal_mcp_server() instead",
                DeprecationWarning,
                stacklevel=2,
            )

        mcp_activities = None
        if mcp_servers:
            # The shared Activity layer requires MCP v2, but the legacy OpenAI
            # provider path remains importable with MCP v1.
            try:
                from temporalio.mcp._activities import _MCPActivities
                from temporalio.openai_agents._mcp_backend import (
                    _mcp_server_backend_factory,
                )
            except ImportError as err:
                raise RuntimeError(
                    "mcp_servers requires the 'mcp' extra and MCP Python SDK v2; "
                    "install temporalio-openai-agents[mcp]"
                ) from err

            mcp_activities = _MCPActivities(
                {
                    name: _mcp_server_backend_factory(name, factory)
                    for name, factory in mcp_servers.items()
                },
                idle_timeout=mcp_connection_idle_timeout,
            )

        resolvable_env_vars = _snapshot_resolvable_env_vars(resolvable_worker_env_vars)
        self._resolvable_env_vars = resolvable_env_vars
        self._on_host_providers: list[OnHostSandboxClientProvider] = (
            [p for p in sandbox_clients if isinstance(p, OnHostSandboxClientProvider)]
            if register_activities
            else []
        )

        # Delay activity construction until they are actually needed
        def add_activities(
            activities: Sequence[Callable] | None,
        ) -> Sequence[Callable]:
            if not register_activities:
                return activities or []

            model_activity = ModelActivity(
                model_provider, resolvable_worker_env_vars=resolvable_env_vars
            )
            new_activities = [
                model_activity.invoke_model_activity,
                model_activity.invoke_model_activity_streaming,
            ]

            if mcp_activities:
                new_activities.extend(mcp_activities.activities)

            server_names = [server.name for server in mcp_server_providers]
            if len(server_names) != len(set(server_names)):
                raise ValueError(
                    "More than one mcp server registered with the same name. Please provide unique names."
                )
            for mcp_server in mcp_server_providers:
                new_activities.extend(mcp_server._get_activities())

            sandbox_names = [sc.name for sc in sandbox_clients]
            if len(sandbox_names) != len(set(sandbox_names)):
                raise ValueError(
                    "More than one sandbox client registered with the same name. Please provide unique names."
                )

            for sandbox_provider in sandbox_clients:
                new_activities.extend(
                    sandbox_provider._get_activities(resolvable_env_vars)
                )

            return list(activities or []) + new_activities

        def workflow_runner(runner: WorkflowRunner | None) -> WorkflowRunner:
            if not runner:
                raise ValueError("No WorkflowRunner provided to the OpenAI plugin.")

            # If in sandbox, add additional passthrough
            if isinstance(runner, SandboxedWorkflowRunner):
                return dataclasses.replace(
                    runner,
                    restrictions=runner.restrictions.with_passthrough_modules(
                        "openai", "agents", "mcp", "mcp_types"
                    ),
                )
            return runner

        if not use_otel_instrumentation:
            interceptor = OpenAIAgentsContextPropagationInterceptor(
                add_temporal_spans=add_temporal_spans,
            )
        else:
            from opentelemetry import trace as otel_trace

            from ._otel_trace_interceptor import (
                OTelOpenAIAgentsContextPropagationInterceptor,
            )

            provider = otel_trace.get_tracer_provider()
            if not isinstance(provider, ReplaySafeTracerProvider):
                raise ValueError(
                    "Global tracer provider must a ReplaySafeTracerProvider. Use temporalio.contrib.opentelemtry.create_trace_provider to create one."
                )

            interceptor = OTelOpenAIAgentsContextPropagationInterceptor(
                add_temporal_spans=add_temporal_spans,
            )

        @asynccontextmanager
        async def run_context() -> AsyncGenerator[None, None]:
            if mcp_activities:
                async with mcp_activities.run_context():
                    with self.tracing_context():
                        with _set_open_ai_agent_temporal_overrides(
                            model_params,
                            start_spans_in_replay=use_otel_instrumentation,
                        ):
                            yield
            else:
                with self.tracing_context():
                    with _set_open_ai_agent_temporal_overrides(
                        model_params,
                        start_spans_in_replay=use_otel_instrumentation,
                    ):
                        yield

        super().__init__(
            name="OpenAIAgentsPlugin",
            data_converter=_data_converter,
            interceptors=[interceptor, ModelBehaviorErrorInterceptor()],
            activities=add_activities,
            workflow_runner=workflow_runner,
            workflow_failure_exception_types=[AgentsWorkflowError],
            run_context=lambda: run_context(),
        )

    async def run_worker(
        self, worker: Worker, next: Callable[[Worker], Awaitable[None]]
    ) -> None:
        """Run the worker, and with it a Worker for each ``OnHostSandboxClientProvider``.

        When one of them stops, the others are shut down.
        """
        if not self._on_host_providers:
            return await super().run_worker(worker, next)
        await super().run_worker(
            worker, lambda main: self._run_with_on_host_workers(main, next)
        )

    async def _run_with_on_host_workers(
        self, worker: Worker, next: Callable[[Worker], Awaitable[None]]
    ) -> None:
        from temporalio.client import Client

        # The main Worker's client without its plugins, so this plugin doesn't
        # configure or run the on-host Workers as main Workers.
        client_config = worker.client.config(active_config=True)
        client_config["plugins"] = []
        client = Client(**client_config)
        # Their sandbox operations ran on the main Worker before, so they keep its
        # Activity setup.
        config = worker.config(active_config=True)
        on_host: list[Worker] = []
        try:
            for provider in self._on_host_providers:
                task_queue = provider._task_queue_for(worker.task_queue)
                try:
                    on_host.append(
                        Worker(
                            client,
                            task_queue=task_queue,
                            activities=provider._get_activities(
                                self._resolvable_env_vars
                            ),
                            interceptors=config.get("interceptors", []),
                            max_concurrent_activities=config.get(
                                "max_concurrent_activities"
                            ),
                            tuner=config.get("tuner"),
                            max_activities_per_second=config.get(
                                "max_activities_per_second"
                            ),
                            max_task_queue_activities_per_second=config.get(
                                "max_task_queue_activities_per_second"
                            ),
                            graceful_shutdown_timeout=config.get(
                                "graceful_shutdown_timeout", timedelta()
                            ),
                        )
                    )
                except Exception as err:
                    # Core refuses a second Worker on the queue, such as when
                    # another plugin on this Worker has an on-host provider with
                    # the same name and Worker name, or another Worker in this
                    # process polls the same main Task Queue.
                    raise RuntimeError(
                        "Cannot start the Worker of OnHostSandboxClientProvider "
                        f"{provider.name!r} on Task Queue {task_queue!r}: {err}"
                    ) from err
        except Exception:
            await asyncio.gather(
                _discard_unstarted(worker, next),
                *(_discard_unstarted(w, Worker.run) for w in on_host),
            )
            raise

        workers = [worker, *on_host]
        runs = [
            asyncio.ensure_future(next(worker)),
            *(asyncio.ensure_future(w.run()) for w in on_host),
        ]
        try:
            await asyncio.wait(runs, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stops = [
                asyncio.create_task(w.shutdown())
                for w, run in zip(workers, runs)
                if not run.done()
            ]
            try:
                results = await asyncio.gather(*runs, return_exceptions=True)
            finally:
                # A run that failed before its Worker started never completes a
                # shutdown.
                for stop in stops:
                    stop.cancel()
        for result in results:
            if isinstance(result, BaseException):
                raise result

    def version(self) -> str:
        """Return this package's version, which worker heartbeats report."""
        try:
            return importlib.metadata.version("temporalio-openai-agents")
        except importlib.metadata.PackageNotFoundError:
            return ""

    @contextmanager
    def tracing_context(self) -> Generator[None, None, None]:
        """Context manager for setting up OpenAI Agents tracing instrumentation.

        This should be called if AgentsSDK traces and/or spans are started outside of the context of a worker.
        For example:

        .. code-block:: python

            with env.openai_agents_plugin.tracing_context():
                with trace("External trace"):
                    with custom_span("External span"):
                        workflow_handle = await new_client.start_workflow(
                            ...
                        )

        Yields:
            Context with tracing instrumentation enabled.
        """
        # Set up OTEL instrumentation if enabled
        otel_instrumentation_installed = False
        if self._use_otel_instrumentation:
            from opentelemetry import trace

            _install_otel_instrumentation(trace.get_tracer_provider())
            otel_instrumentation_installed = True
        try:
            yield
        finally:
            # Clean up OTEL instrumentation
            if otel_instrumentation_installed:
                _uninstall_otel_instrumentation()


async def _discard_unstarted(
    worker: Worker, run: Callable[[Worker], Awaitable[None]]
) -> None:
    """Run a Worker that was never started to a shutdown, so it releases its Task Queue."""
    stop = asyncio.create_task(worker.shutdown())
    try:
        await run(worker)
    except Exception:
        pass
    finally:
        stop.cancel()
