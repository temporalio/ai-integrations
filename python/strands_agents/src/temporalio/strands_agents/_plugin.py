from __future__ import annotations

import importlib.metadata
import inspect
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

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

if TYPE_CHECKING:
    from mcp import Client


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
    the ``mcp`` extra. A factory takes no arguments, or one required positional
    parameter, which receives the ``factory_argument`` of the workflow-side
    ``TemporalMCPClient`` (a JSON value, ``None`` when the handle sets none); a
    factory whose positional parameters all have defaults is called with no
    arguments. The worker calls a factory each time it opens a connection, so
    return a new ``mcp.Client`` and transport from every call instead of
    caching one. Workflow-side ``TemporalMCPClient(server="...")`` discovers
    tools by running ``list-tools``; whether it lists once per workflow or once
    per agent turn is controlled by its ``cache_tools`` option. Don't register
    the same server name through ``MCPPlugin`` or ``OpenAIAgentsPlugin`` on the
    same worker: the activity names clash.

    ``mcp_connection_idle_timeout`` controls how long a worker-process MCP
    connection is kept open between activities before it is disconnected; the
    timer resets on every reuse. Defaults to 5 minutes. ``None`` keeps
    connections until the worker shuts down, and zero closes them as soon as
    they are idle. Only servers that negotiate the modern MCP protocol share a
    connection; a server on an older protocol, such as one built with MCP
    Python SDK 1.x, gets a new connection for every activity, and so does a
    handle with a non-``None`` ``factory_argument``, whose client is closed
    when its activity ends.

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
        mcp_clients: Mapping[str, Callable[[], Client] | Callable[[Any], Client]]
        | None = None,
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
                    server: _client_factory(server, factory)
                    for server, factory in mcp_clients.items()
                },
                connection_idle_timeout=mcp_connection_idle_timeout,
            )
            # MCPPlugin passes its activities as a list.
            activities.extend(cast(Sequence[Callable], mcp_plugin.activities))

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
            interceptors=[AgentLoopErrorInterceptor()],
            run_context=mcp_plugin.run_context if mcp_plugin else None,
        )

    def version(self) -> str:
        """Return this package's version, which worker heartbeats report."""
        try:
            return importlib.metadata.version("temporalio-strands-agents")
        except importlib.metadata.PackageNotFoundError:
            return ""


def _client_factory(
    server: str, factory: Callable[[], Client] | Callable[[Any], Client]
) -> Callable[[], Client] | Callable[[Any], Client]:
    import mcp

    # Fail when the plugin is built, not on every activity attempt.
    if not callable(factory):
        kind = type(factory)  # type: ignore[reportUnreachable]
        raise TypeError(
            f"MCP server factory {server!r} is "
            f"{kind.__module__}.{kind.__qualname__}, not callable"
        )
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
        signature = (
            None  # Some callables have no signature; the call reports a mismatch.
        )
    # MCPPlugin passes the handle's factory_argument, None when it set none, to
    # any factory with a positional parameter, even a defaulted one such as
    # ``lambda params=params: ...``, or ``*args``. A factory that binds with no
    # arguments therefore gets a parameterless wrapper, which keeps it called
    # that way, and only a factory that needs exactly one positional argument
    # gets a wrapper that takes the argument: a narrower rule than MCPPlugin's.
    takes_argument = False
    if signature is not None:
        try:
            signature.bind()
        except TypeError:
            try:
                signature.bind(None)
            except TypeError as err:
                # Fail when the plugin is built, not on every activity attempt.
                raise TypeError(
                    f"MCP server factory {server!r} must take no arguments or one "
                    f"positional parameter: {err}"
                ) from err
            takes_argument = True

    def check(client: Any) -> Client:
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

    if takes_argument:
        with_argument = cast("Callable[[Any], Client]", factory)

        def create_with_argument(argument: Any) -> Client:
            return check(with_argument(argument))

        return create_with_argument

    without_argument = cast("Callable[[], Client]", factory)

    def create() -> Client:
        return check(without_argument())

    return create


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
