from __future__ import annotations

import importlib.metadata
import inspect
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from botocore.config import Config as BotocoreConfig
from strands.models import BedrockModel, Model
from strands.models.bedrock import DEFAULT_READ_TIMEOUT
from strands.types.exceptions import ContextWindowOverflowException

from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.converter import DataConverter, DefaultPayloadConverter
from temporalio.exceptions import ApplicationError
from temporalio.plugin import SimplePlugin
from temporalio.worker import WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from ._failure_converter import (
    strands_failure_converter_class,
    strands_failure_converter_class_keeping_caller,
)
from ._model_activity import ModelActivity
from ._sandbox_activity import SandboxActivities, SandboxFactory
from ._sync_calls import refuse_sync_calls_in_workflows
from ._sync_tools import run_sync_tools_in_workflows
from ._worker_env_ref import AllowAllWorkerEnvVars
from ._workflow_failure import AgentLoopErrorInterceptor
from ._workflow_time import install_workflow_time

# The value type of mcp_clients. It is bound at run time, so the evaluated
# constructor annotations are usable types. Without the mcp extra, no caller can
# pass a NexusService, so the type is only the factory.
if TYPE_CHECKING:
    from mcp import Client

    from temporalio.mcp import NexusService

    _MCPClientValue: TypeAlias = (
        Callable[[], Client] | Callable[[Any], Client] | NexusService
    )
else:
    try:
        from mcp import Client
    except ImportError:
        # MCP Python SDK v1 has no Client; mcp_clients needs v2.
        _MCPClientValue = Callable[..., Any]
    else:
        try:
            from temporalio.mcp import NexusService
        except ImportError:
            _MCPClientValue = Callable[[], Client] | Callable[[Any], Client]
        else:
            _MCPClientValue = (
                Callable[[], Client] | Callable[[Any], Client] | NexusService
            )


def _default_bedrock_model() -> Model:
    # Temporal owns retries so Botocore must not retry within an activity attempt.
    return BedrockModel(
        boto_client_config=BotocoreConfig(
            read_timeout=DEFAULT_READ_TIMEOUT,
            retries={"max_attempts": 0},
        )
    )


class StrandsPlugin(SimplePlugin):
    """Temporal Worker plugin for the Strands Agents SDK.

    When ``models`` is supplied, registers a single pair of model invocation
    activities; each call carries the chosen ``model_name`` in its input and
    the worker resolves it against the factories. Factories are called lazily
    on first use, then cached for the worker's lifetime. Use the same name in
    ``TemporalAgent(model=...)`` inside the workflow.

    When ``mcp_clients`` is supplied, registers the activities of a
    ``temporalio.mcp.MCPPlugin`` (``temporalio.mcp.{server}.list-tools``,
    ``temporalio.mcp.{server}.call-tool`` and the other MCP operations) for each
    entry. Each factory returns an ``mcp.Client`` (MCP Python SDK v2) and needs
    the ``mcp`` extra. The worker calls a factory each time it opens a
    connection, so return a new ``mcp.Client`` and transport from every call
    instead of caching one. Workflow-side ``TemporalMCPClient(server="...")``
    discovers tools by running ``list-tools``; whether it lists once per
    workflow or once per agent turn is controlled by its ``cache_tools``
    option. Don't register the same server name through ``MCPPlugin`` or
    ``OpenAIAgentsPlugin`` on the same worker: the activity names clash.

    An ``mcp_clients`` value can also be a ``temporalio.mcp.NexusService``.
    Then the workflow-side ``TemporalMCPClient`` lists and calls tools through
    Nexus operations of that service, run directly by the workflow, and the
    plugin registers no Activities for that name. ``NexusService`` needs
    ``temporalio-mcp[nexus]``.

    A factory's signature says whether it takes the workflow's
    ``factory_argument``. A factory that can be called with no arguments, such
    as ``lambda: Client(...)`` or ``lambda params=params: Client(params)``, is
    always called with none, so its defaults stay as written. A factory with
    exactly one required positional parameter, such as
    ``def per_caller(caller_id: str) -> Client``, is called with the
    ``factory_argument`` of the ``TemporalMCPClient`` that runs the Activity.
    Any other signature raises ``TypeError`` here. An MCP Activity whose
    ``TemporalMCPClient`` passes an argument the factory does not take, or
    passes none to a factory that takes one, fails without retries with type
    ``MCPServerFactoryArgumentError``. The argument is recorded in workflow
    history, so it must be JSON data and must not be a secret: send an
    identifier and resolve credentials inside the factory.

    ``mcp_connection_idle_timeout`` controls how long a worker-process MCP
    connection is kept open between activities before it is disconnected; the
    timer resets on every reuse. Defaults to 5 minutes. ``None`` keeps
    connections until the worker shuts down, and zero closes them as soon as
    they are idle. Only servers that negotiate the modern MCP protocol share a
    connection; a server on an older protocol, such as one built with MCP
    Python SDK 1.x, gets a new connection for every activity. A factory that
    takes a ``factory_argument`` never shares one: each MCP activity calls it,
    opens its own connection (a new process for stdio) and closes it when the
    activity ends, so this timeout does not apply to it.

    When ``sandboxes`` is supplied, registers one stable set of activities that
    dispatches each operation by sandbox name. Each factory receives the
    requesting Workflow run's context and may return a sandbox directly or
    awaitably. The factory is called for every Activity so it can find or recover
    the backing environment. Use the same name in workflow-side
    ``TemporalSandbox(name)`` instances.

    ``resolvable_worker_env_vars`` controls which worker environment variables
    sandbox command ``env`` references may resolve immediately before execution.
    """

    def __init__(
        self,
        *,
        models: dict[str, Callable[[], Model]] | None = None,
        # A Mapping, not a dict: dict is invariant in its value type, so an existing
        # dict[str, Callable[[], Client]] would no longer type-check.
        mcp_clients: Mapping[str, _MCPClientValue] | None = None,
        sandboxes: dict[str, SandboxFactory] | None = None,
        mcp_connection_idle_timeout: timedelta | None = timedelta(minutes=5),
        resolvable_worker_env_vars: Collection[str] | AllowAllWorkerEnvVars = (),
    ) -> None:
        """Build the plugin from optional model, MCP, and sandbox factories.

        If ``models`` is omitted, registers a single ``BedrockModel`` factory
        under the name ``"bedrock"`` with Botocore retries disabled.

        A sandbox factory may return an async context manager when its adapter
        needs cleanup after the Activity finishes.
        """
        default_name: str | None = None
        if models is None:
            models = {"bedrock": _default_bedrock_model}
            default_name = "bedrock"
        activities: list[Callable] = []
        if models:
            ma = ModelActivity(models, default_name=default_name)
            activities.extend(
                [
                    ma.invoke_model,
                    ma.invoke_model_streaming,
                    ma.invoke_stateful_model,
                    ma.invoke_stateful_model_streaming,
                    ma.get_model_config,
                ]
            )

        sandbox_activities = (
            SandboxActivities(
                sandboxes,
                resolvable_worker_env_vars,
            )
            if sandboxes
            else None
        )
        if sandbox_activities is not None:
            activities.extend(sandbox_activities.activities())

        mcp_plugin = None
        interceptors: list[Any] = [AgentLoopErrorInterceptor()]
        if mcp_clients:
            try:
                from temporalio.mcp import MCPPlugin
            except ImportError as err:
                raise RuntimeError(
                    "mcp_clients requires the 'mcp' extra and MCP Python SDK v2; "
                    "install temporalio-strands-agents[mcp]"
                ) from err

            mcp_plugin = MCPPlugin(
                {
                    server: factory
                    if _is_nexus_service(factory)
                    else _client_factory(server, factory)
                    for server, factory in mcp_clients.items()
                },
                connection_idle_timeout=mcp_connection_idle_timeout,
            )
            # MCPPlugin passes its activities as a list.
            activities.extend(cast(Sequence[Callable], mcp_plugin.activities))
            # MCPPlugin registers each name with a worker interceptor, which
            # tells the workflow-side client whether the name is a Nexus
            # service. A temporalio-mcp release without Nexus support has none.
            interceptors.extend(cast("Sequence[Any]", mcp_plugin.interceptors or []))

        super().__init__(
            "aws.StrandsPlugin",
            workflow_runner=_workflow_runner,
            data_converter=_data_converter,
            activities=activities or None,
            # Strands re-raises this when its conversation manager cannot reduce the
            # context any further; fail the workflow instead of retrying the task forever.
            workflow_failure_exception_types=[ContextWindowOverflowException],
            # StructuredOutputException and MaxTokensReachedException come from model
            # answers already in History; fail the Workflow when one escapes it.
            interceptors=interceptors,
            run_context=mcp_plugin.run_context if mcp_plugin else None,
        )

    def version(self) -> str:
        """Return this package's version, which worker heartbeats report."""
        try:
            return importlib.metadata.version("temporalio-strands-agents")
        except importlib.metadata.PackageNotFoundError:
            return ""


def _is_nexus_service(value: object) -> bool:
    try:
        from temporalio.mcp import NexusService
    except ImportError:
        return False
    return isinstance(value, NexusService)


def _client_factory(server: str, factory: Any) -> Callable[[Any], Client]:
    import mcp

    # Fail when the plugin is built, not on every activity attempt.
    if not callable(factory):
        kind = type(factory)  # type: ignore[reportUnreachable]
        raise TypeError(
            f"MCP server factory {server!r} is "
            f"{kind.__module__}.{kind.__qualname__}, not callable"
        )
    takes_argument = _factory_takes_argument(server, factory)

    # MCPPlugin passes the factory argument to any factory with a positional
    # parameter, None when the workflow supplied none, even to a defaulted one
    # such as ``lambda params=params: ...``. So the wrapper always takes it and
    # calls a factory that can be called with no arguments with none, keeping
    # its defaults. Whether the argument is None, not the wrapper's arity,
    # decides whether MCPPlugin reuses a pooled connection.
    def create(argument: Any) -> Client:
        if takes_argument:
            if argument is None:
                raise ApplicationError(
                    f"MCP server factory {server!r} takes a factory argument, but "
                    "the workflow's TemporalMCPClient passed none; pass "
                    f"TemporalMCPClient(server={server!r}, factory_argument=...)",
                    type="MCPServerFactoryArgumentError",
                    non_retryable=True,
                )
            client = cast("Callable[[Any], Client]", factory)(argument)
        else:
            if argument is not None:
                raise ApplicationError(
                    f"MCP server factory {server!r} takes no arguments, but the "
                    "workflow's TemporalMCPClient passed a factory_argument; give "
                    "the factory one required positional parameter to receive it",
                    type="MCPServerFactoryArgumentError",
                    non_retryable=True,
                )
            client = cast("Callable[[], Client]", factory)()
        if not isinstance(client, mcp.Client):
            kind = type(client)
            if inspect.iscoroutine(client):
                # An async factory; close it so Python doesn't warn it was never awaited.
                client.close()
            raise ApplicationError(
                f"MCP server factory {server!r} returned "
                f"{kind.__module__}.{kind.__qualname__}, not mcp.Client; "
                "mcp_clients factories must return an mcp.Client "
                "(see the upgrade notes in the plugin README)",
                type="MCPServerFactoryTypeError",
                non_retryable=True,
            )
        transport = client.server
        if callable(transport) and not hasattr(transport, "__aenter__"):
            # The shape a factory written for Strands' MCPClient takes when only its
            # import changes: mcp.Client(lambda: stdio_client(...)).
            raise ApplicationError(
                f"MCP server factory {server!r} returned an mcp.Client whose server "
                "is a function; pass the transport itself, a StdioServerParameters "
                "or a URL, not a function that returns the transport "
                "(see the upgrade notes in the plugin README)",
                type="MCPServerFactoryTransportError",
                non_retryable=True,
            )
        return client

    return create


def _factory_takes_argument(server: str, factory: Callable[..., object]) -> bool:
    """Return whether an ``mcp_clients`` factory receives the factory argument.

    A factory that can be called with no arguments never receives it, so a
    defaulted parameter keeps its default. A factory that needs exactly one
    positional argument always receives it. Any other signature raises
    ``TypeError``, so the plugin fails when it is built, not on every activity
    attempt.
    """
    try:
        if sys.version_info >= (3, 14):
            import annotationlib  # type: ignore[reportUnreachable]

            # Only the parameters matter; don't evaluate deferred annotations, which
            # may name imports that exist only under TYPE_CHECKING.
            signature = inspect.signature(
                factory, annotation_format=annotationlib.Format.STRING
            )
        else:
            signature = inspect.signature(factory)  # type: ignore[reportUnreachable]
    except (TypeError, ValueError):
        # Some callables have no signature; the call reports a mismatch.
        return False
    try:
        signature.bind()
    except TypeError:
        pass
    else:
        return False
    try:
        signature.bind(None)
    except TypeError as err:
        raise TypeError(
            f"MCP server factory {server!r} must take no arguments, or exactly one "
            "required positional argument, which receives the TemporalMCPClient's "
            f"factory_argument; its signature is {signature}"
        ) from err
    return True


def _workflow_runner(runner: WorkflowRunner | None) -> WorkflowRunner:
    # Strands' sync calls start a thread from the passed-through (host) strands
    # modules, so the sandbox's thread restrictions never see it. Refuse them here,
    # for every runner.
    refuse_sync_calls_in_workflows()
    if not runner:
        raise ValueError("No WorkflowRunner provided to the Strands plugin.")
    install_workflow_time()
    run_sync_tools_in_workflows()
    if isinstance(runner, SandboxedWorkflowRunner):
        return replace(
            runner,
            restrictions=runner.restrictions.with_passthrough_modules(
                "strands",
                "strands_tools",
                "mcp",
                "mcp_types",
                # ``pydantic`` is already in the SDK default passthrough; extend it
                # to its compiled validation core and ``Annotated`` helper.
                "pydantic_core",
                "annotated_types",
            ),
        )
    return runner


def _data_converter(converter: DataConverter | None) -> DataConverter:
    if converter is None:
        converter = pydantic_data_converter
        payload_converter_class = converter.payload_converter_class
    elif converter.payload_converter_class is DefaultPayloadConverter:
        payload_converter_class = pydantic_data_converter.payload_converter_class
    else:
        # Keep the caller's payload converter (for example ``pydantic_data_converter``),
        # but still install the failure converter: Activity-tool interrupts and the
        # non-retryable Strands exceptions depend on it.
        payload_converter_class = converter.payload_converter_class
        return replace(
            converter,
            payload_converter_class=payload_converter_class,
            failure_converter_class=strands_failure_converter_class_keeping_caller(
                converter.failure_converter_class
            ),
        )
    return replace(
        converter,
        payload_converter_class=payload_converter_class,
        failure_converter_class=strands_failure_converter_class(
            converter.failure_converter_class
        ),
    )
