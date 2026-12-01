"""Replay a recorded run of the fleet triage agent through both plugins.

In the recorded run a NeMo Relay guardrail rejected the P0 ticket, the workflow waited for the
``approve_tool`` update, and the second attempt of the tool went through. Replaying it shows that
the workflow-side code (headers, governance state, dynamic handlers) is deterministic and that
neither plugin has side effects during replay.

The history was recorded with ``temporalio`` 1.37.0 and ``temporalio-openai-agents`` 2.0.0, with
a scripted test model. The client identity was ``recorder`` and stack traces were removed, so the
file holds no machine names or local paths.

The recorded rejection carries no bound arguments, so replay also covers the workflow's fallback
to the model's arguments.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from temporalio.client import WorkflowHistory
from temporalio.nemo_relay import NeMoRelayPlugin
from temporalio.openai_agents import ModelActivityParameters, OpenAIAgentsPlugin
from temporalio.worker import Replayer
from tests.fleet_triage import FleetTriageAgent
from tests.helpers.relay import RelayEvents

# Replay is promised only within a major (see AGENTS.md), so only the histories
# in the current major's folder replay.
REPLAY_MAJOR = 0
HISTORIES = Path(__file__).with_name("histories") / f"{REPLAY_MAJOR}.x"


@pytest.mark.parametrize(
    "file_name",
    [
        # Rejected by the guardrail, approved through the update, then run again.
        "governed-tool-approval-workflow-history.json",
    ],
)
async def test_replay(file_name: str, relay_events: RelayEvents) -> None:
    history = WorkflowHistory.from_json(
        "fleet-triage", (HISTORIES / file_name).read_text(encoding="utf-8")
    )
    replayer = Replayer(
        workflows=[FleetTriageAgent],
        plugins=[
            NeMoRelayPlugin(),
            OpenAIAgentsPlugin(
                model_params=ModelActivityParameters(
                    start_to_close_timeout=timedelta(seconds=30)
                )
            ),
        ],
    )
    await replayer.replay_workflow(history)  # raises on nondeterminism
    await relay_events.flush()
    assert relay_events.events == []  # replay emits nothing to Relay
