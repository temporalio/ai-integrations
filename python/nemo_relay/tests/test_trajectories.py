"""Agent-typed activity scopes are what Relay's ATIF exporter turns into trajectories."""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import nemo_relay
import pytest
from nemo_relay import llm

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.nemo_relay import NeMoRelayPlugin
from temporalio.worker import Worker

PLUGINS_TOML = """
version = 1
[[components]]
kind = "observability"
enabled = true
[components.config]
version = 4
[components.config.atif]
enabled = true
output_directory = {directory}
"""


async def _model(
    request: nemo_relay.LLMRequest,  # pyright: ignore[reportUnusedParameter]
) -> dict[str, Any]:
    message = {"role": "assistant", "content": "done"}
    return {
        "model": "stand-in",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


@activity.defn
async def agent_step(prompt: str) -> str:
    """One model call through Relay's managed LLM pipeline."""
    request = nemo_relay.LLMRequest(
        {}, {"model": "stand-in", "messages": [{"role": "user", "content": prompt}]}
    )
    response: Any = await llm.execute("nim", request, _model, model_name="stand-in")
    return str(response["choices"][0]["message"]["content"])


@workflow.defn
class TwoStepWorkflow:
    @workflow.run
    async def run(self) -> list[str]:
        return [
            await workflow.execute_activity(
                agent_step, prompt, start_to_close_timeout=timedelta(seconds=10)
            )
            for prompt in ("plan", "answer")
        ]


@pytest.mark.parametrize(("agent_activities", "trajectories"), [(True, 2), (False, 0)])
async def test_each_agent_activity_writes_a_trajectory_in_the_runs_session(
    client: Client, tmp_path: Path, agent_activities: bool, trajectories: int
) -> None:
    out = tmp_path / "atif"
    plugins_toml = tmp_path / "plugins.toml"
    plugins_toml.write_text(PLUGINS_TOML.format(directory=json.dumps(str(out))))
    config = client.config()
    config["plugins"] = [
        NeMoRelayPlugin(plugins_toml=plugins_toml, agent_activities=agent_activities)
    ]
    plugged = Client(**config)

    task_queue = f"atif-{uuid.uuid4()}"
    async with Worker(
        plugged,
        task_queue=task_queue,
        workflows=[TwoStepWorkflow],
        activities=[agent_step],
    ):
        handle = await plugged.start_workflow(
            TwoStepWorkflow.run, id=f"wf-{uuid.uuid4()}", task_queue=task_queue
        )
        assert await handle.result() == ["done", "done"]
    run_id = (await handle.describe()).run_id

    # Worker.run has returned, so the plugin has flushed and closed Relay's exporters.
    written = [json.loads(path.read_text()) for path in sorted(out.glob("*.json"))]
    assert len(written) == trajectories
    assert {doc["session_id"] for doc in written} <= {run_id}
    assert len({doc["trajectory_id"] for doc in written}) == trajectories
