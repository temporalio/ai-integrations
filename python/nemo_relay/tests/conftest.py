"""Common pytest hooks and fixtures for this integration."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path

import pytest
import pytest_asyncio
from agents.tracing import set_trace_processors
from nemo_relay import subscribers

from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from tests.helpers.environment import create_test_environment
from tests.helpers.plugin_meta import load_plugin_meta
from tests.helpers.provenance import ProvenanceError, check_provenance
from tests.helpers.relay import RelayEvents

PLUGIN_ROOT = Path(__file__).resolve().parents[1]

# The OpenAI Agents SDK exports traces to OpenAI by default. Tests have no key and need no export.
set_trace_processors([])


def pytest_runtest_setup(item):  # type: ignore[reportMissingParameterType]
    """Print a newline so that custom printed output starts on a new line."""
    if item.config.getoption("-s"):
        print()


def pytest_sessionstart(session: pytest.Session) -> None:
    """Abort unless the installed plugin is the non-editable build of this checkout."""
    if hasattr(session.config, "workerinput"):
        return
    plugin = load_plugin_meta(PLUGIN_ROOT)
    try:
        check_provenance(
            plugin.coordinate,
            plugin.package_relpath,
        )
    except ProvenanceError as exc:
        pytest.exit(f"provenance guard failed: {exc}", returncode=1)


@pytest_asyncio.fixture(scope="session")
async def env() -> AsyncGenerator[WorkflowEnvironment, None]:
    """Connect to the shared Temporal development server."""
    environment = await create_test_environment()
    yield environment
    await environment.shutdown()


@pytest_asyncio.fixture
async def client(env: WorkflowEnvironment) -> Client:
    """Return the local environment's client."""
    return env.client


@pytest.fixture
def relay_events() -> Iterator[RelayEvents]:
    """Collect every NeMo Relay event this process emits during the test."""
    sink = RelayEvents()
    name = f"test-sink-{id(sink)}"
    subscribers.register(name, sink.record)
    try:
        yield sink
    finally:
        subscribers.flush()
        subscribers.deregister(name)


# There is an issue in tests sometimes in GitHub Actions where even though all tests
# pass, an unclear outer area is killing the process with a bad exit code. This
# hook forcefully kills the process as success when the exit code from pytest
# is a success.
@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_cmdline_main(config):  # type: ignore[reportMissingParameterType, reportUnusedParameter]
    """Preserve the successful exit workaround without disrupting xdist."""
    result = yield
    exit_code = result.get_result()
    numprocesses = getattr(config.option, "numprocesses", None)
    running_with_xdist = hasattr(config, "workerinput") or numprocesses not in (
        None,
        0,
        "0",
    )
    if exit_code == 0 and not running_with_xdist:
        os._exit(0)
    return exit_code
