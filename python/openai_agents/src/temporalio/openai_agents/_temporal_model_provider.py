"""Model provider that resolves model names to Temporal activity stubs."""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from agents import Agent, Model, ModelProvider, ModelSettings, RunConfig
from agents.run_config import CallModelData, CallModelInputFilter, ModelInputData

from temporalio.openai_agents._event_groups import start_model_call
from temporalio.openai_agents._model_parameters import ModelActivityParameters
from temporalio.openai_agents._temporal_model_stub import _TemporalModelStub

_current_agent: ContextVar[Agent[Any] | None] = ContextVar(
    "temporal_openai_agents_current_agent", default=None
)
# The run-level ``RunConfig.model_settings`` of the run in progress. Model stubs receive
# settings already merged with these, so they are carried separately to the activity.
_current_run_model_settings: ContextVar[ModelSettings | None] = ContextVar(
    "temporal_openai_agents_run_model_settings", default=None
)


@contextmanager
def capture_scope(
    run_model_settings: ModelSettings | None = None,
) -> Generator[None, None, None]:
    """Scope one run: expose its run-level model settings and discard captured agents on exit.

    Must be entered and exited in the same task. Entering removes any agent captured by an
    enclosing run, and exiting restores the caller's context so the variables are unset again.
    """
    token = _current_agent.set(None)
    settings_token = _current_run_model_settings.set(run_model_settings)
    try:
        yield
    finally:
        _current_run_model_settings.reset(settings_token)
        _current_agent.reset(token)


class _CaptureAgentFilter:
    """A ``call_model_input_filter`` that records the active agent, then defers to the user's."""

    def __init__(self, wrapped: CallModelInputFilter | None) -> None:
        self.wrapped = wrapped

    def __call__(
        self, data: CallModelData[Any]
    ) -> ModelInputData | Awaitable[ModelInputData]:
        """Record ``data.agent`` and return the wrapped filter's result unchanged.

        Raises:
            ValueError: If the agent's model is a ``Model`` object. The SDK would call it
                in the Workflow, so only names that the provider resolves are allowed,
                and the stubs of runs that started on copies of the agents.
        """
        if data.agent.model is not None and not isinstance(
            data.agent.model, (str, _TemporalModelStub)
        ):
            raise ValueError(
                "Temporal workflows require a model name to be a string in the agent."
            )
        _current_agent.set(data.agent)
        start_model_call()
        if self.wrapped is None:
            return data.model_data
        return self.wrapped(data)


class _TemporalModelProvider(ModelProvider):
    """Resolves string and ``None`` model names to stubs that run as Temporal activities.

    ``ModelProvider.get_model`` only receives the model name, so the agent used for activity
    summaries is captured by :meth:`install` from ``CallModelData`` and read when the stub
    builds the activity input. The agent lives in a ``ContextVar`` so that concurrent runs,
    such as agents used as tools, each see their own agent. :func:`capture_scope` clears it
    when a run ends.
    """

    def __init__(self, model_params: ModelActivityParameters) -> None:
        self._model_params = model_params

    def get_model(self, model_name: str | None) -> Model:
        """Return a stub that runs the model call as a Temporal activity."""
        return _TemporalModelStub(
            model_name,
            model_params=self._model_params,
            agent=None,
            current_agent=_current_agent.get,
            current_run_model_settings=_current_run_model_settings.get,
        )

    def install(self, run_config: RunConfig) -> RunConfig:
        """Return ``run_config`` using this provider and an agent-capturing input filter."""
        user_filter = run_config.call_model_input_filter
        if isinstance(user_filter, _CaptureAgentFilter):
            capture_filter = user_filter
        else:
            capture_filter = _CaptureAgentFilter(user_filter)
        return dataclasses.replace(
            run_config, model_provider=self, call_model_input_filter=capture_filter
        )


def install_model_provider(
    model_params: ModelActivityParameters, run_config: RunConfig
) -> RunConfig:
    """Route model resolution in ``run_config`` through the Temporal model provider.

    A nested run, such as an agent used as a tool, inherits the parent's ``run_config`` and
    keeps its provider.
    """
    provider = run_config.model_provider
    if not isinstance(provider, _TemporalModelProvider):
        provider = _TemporalModelProvider(model_params)
    return provider.install(run_config)
