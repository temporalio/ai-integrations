"""``NeMoRelayPlugin``: wires the interceptor and the Relay plugin host into a Temporal worker."""

from __future__ import annotations

import asyncio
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


class _RelayHost:
    """Relay's plugin host, activated once for all the workers of one plugin.

    Relay has one plugin host in a process and refuses a second activation while one is active.
    So the workers that share a plugin share one activation: the first to start activates the
    host, and the last to stop closes it.
    """

    def __init__(
        self, plugin_config: Any | None, plugins_toml: str | os.PathLike[str] | None
    ) -> None:
        self._plugin_config = plugin_config
        self._plugins_toml = plugins_toml
        self._lock = asyncio.Lock()
        self._users = 0
        self._activation: Any = None

    @asynccontextmanager
    async def use(self) -> AsyncGenerator[None]:
        """Keep the host active while the block runs."""
        import nemo_relay.plugin as relay_plugin
        from nemo_relay import subscribers

        async with self._lock:
            if self._users == 0:
                config: Any = (
                    self._plugin_config
                    if self._plugin_config is not None
                    else relay_plugin.PluginConfig()
                )
                self._activation = await relay_plugin.initialize(
                    config, self._plugins_toml
                )
            self._users += 1
        try:
            yield
        finally:
            async with self._lock:
                self._users -= 1
                try:
                    await subscribers.flush_async()
                finally:
                    if self._users == 0:
                        activation, self._activation = self._activation, None
                        await activation.close()


class NeMoRelayPlugin(SimplePlugin):
    """Temporal plugin for NVIDIA NeMo Relay.

    .. warning::
        Pre-release. APIs may change.

    Adds :class:`~._interceptor.NeMoRelayInterceptor` to the client and worker and, when a Relay
    plugin configuration is given, activates Relay's plugin host (observability exporters, PII
    redaction, pricing, custom policy components) while a worker of the plugin runs. Relay has
    one plugin host in a process, so the workers of one plugin share it. A second plugin with a
    Relay configuration of its own cannot start a worker in the same process while the first
    one's host is active: Relay refuses the second activation. An application that activates
    the host itself gives the plugin no configuration.

    For each activity of the worker it also registers the activity type that a governed tool call
    is scheduled on, ``nemo_relay.governed.<activity name>`` (see :mod:`._entry_points`). A worker
    that does not have the plugin does not have that type, so it cannot run a governed call,
    unless it has a dynamic activity, which takes every type.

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
        host = _RelayHost(plugin_config, plugins_toml)

        @asynccontextmanager
        async def run_context() -> AsyncGenerator[None]:
            if plugin_config is None and plugins_toml is None:
                yield
                return
            async with host.use():
                yield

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
