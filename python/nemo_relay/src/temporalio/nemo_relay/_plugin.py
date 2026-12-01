"""``NeMoRelayPlugin``: wires the interceptor and the Relay plugin host into a Temporal worker."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import AsyncGenerator, Collection
from contextlib import asynccontextmanager
from typing import Any

from temporalio.nemo_relay._entry_points import with_governed_entry_points
from temporalio.nemo_relay._interceptor import NeMoRelayInterceptor
from temporalio.plugin import SimplePlugin
from temporalio.worker import WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

# ``nemo_relay`` is a native extension with process-global registries, so the workflow sandbox
# must not import a second copy. A workflow file that imports it, for example for ``ScopeType``
# constants, gets the worker's copy.
_PASSTHROUGH_MODULES = ("nemo_relay",)


class NeMoRelayPlugin(SimplePlugin):
    """Temporal plugin for NVIDIA NeMo Relay.

    .. warning::
        Pre-release. APIs may change.

    Adds :class:`~._interceptor.NeMoRelayInterceptor` to the client and worker and, when a Relay
    plugin configuration is given, activates Relay's plugin host (observability exporters, PII
    redaction, pricing, custom policy components) for the lifetime of ``Worker.run``.

    For each activity of the worker it also registers the activity type that a governed tool call
    is scheduled on, ``nemo_relay.governed.<activity name>`` (see :mod:`._entry_points`). A worker
    that does not have the plugin does not have that type, so it cannot run a governed call.

    Compose it after any OpenTelemetry plugin and before the agent framework's plugin
    (``OpenAIAgentsPlugin``, ``LangGraphPlugin``)::

        Client.connect(..., plugins=[NeMoRelayPlugin(plugins_toml="plugins.toml"), OpenAIAgentsPlugin(...)])
    """

    def __init__(
        self,
        *,
        plugin_config: Any | None = None,
        plugins_toml: str | os.PathLike[str] | None = None,
        propagate_client_context: bool = False,
        flush_on_activity_end: bool = True,
        agent_activities: bool | Collection[str] = False,
    ) -> None:
        """Create the plugin.

        Args:
            plugin_config: A ``nemo_relay.plugin.PluginConfig`` (or its dict form). Programmatic
                components, e.g. an in-process policy plugin registered with
                ``nemo_relay.plugin.register``. Overrides values from ``plugins_toml``.
            plugins_toml: Path to a Relay ``plugins.toml`` with built-in components
                (``observability``, ``pii_redaction``, ``pricing``, ...).
            propagate_client_context: See :class:`~._interceptor.NeMoRelayInterceptor`.
            flush_on_activity_end: See :class:`~._interceptor.NeMoRelayInterceptor`.
            agent_activities: See :class:`~._interceptor.NeMoRelayInterceptor`.

        When neither ``plugin_config`` nor ``plugins_toml`` is given, no Relay plugin host is
        activated (events still reach subscribers registered by the application) and the run
        context is a no-op, which also keeps ``Replayer`` runs side-effect free.
        """
        interceptor = NeMoRelayInterceptor(
            propagate_client_context=propagate_client_context,
            flush_on_activity_end=flush_on_activity_end,
            agent_activities=agent_activities,
        )
        self._plugin_config = plugin_config
        self._plugins_toml = plugins_toml

        @asynccontextmanager
        async def run_context() -> AsyncGenerator[None]:
            if plugin_config is None and plugins_toml is None:
                yield
                return
            import nemo_relay.plugin as relay_plugin
            from nemo_relay import subscribers

            config: Any = (
                plugin_config
                if plugin_config is not None
                else relay_plugin.PluginConfig()
            )
            async with relay_plugin.activate(config, plugins_toml):
                try:
                    yield
                finally:
                    await subscribers.flush_async()

        def workflow_runner(runner: WorkflowRunner | None) -> WorkflowRunner:
            if runner is None:
                raise ValueError("No WorkflowRunner provided to NeMoRelayPlugin.")
            if isinstance(runner, SandboxedWorkflowRunner):
                return dataclasses.replace(
                    runner,
                    restrictions=runner.restrictions.with_passthrough_modules(
                        *_PASSTHROUGH_MODULES
                    ),
                )
            return runner

        super().__init__(
            "nvidia.NeMoRelayPlugin",
            interceptors=[interceptor],
            activities=with_governed_entry_points,
            workflow_runner=workflow_runner,
            run_context=run_context,
        )
