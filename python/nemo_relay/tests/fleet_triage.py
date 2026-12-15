"""The GPU fleet triage agent whose recorded run the replay test replays.

Every model call and every tool call is an activity. ``open_maintenance_ticket`` is a governed
tool: when a NeMo Relay guardrail rejects it, the workflow waits for the ``approve_tool`` update.
The replay test needs the workflow and the names and signatures of its activities, so their
bodies are short.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from agents import Agent, Runner

from temporalio import activity, workflow
from temporalio.nemo_relay.workflow import governed_activity_as_tool
from temporalio.openai_agents.workflow import activity_as_tool


@dataclass
class GpuNode:
    node_id: str
    gpu_utilization_pct: int
    temperature_c: int
    status: str


@activity.defn
async def get_gpu_fleet_status() -> list[GpuNode]:
    """Return the current status of every node in the GPU fleet."""
    return [GpuNode("dgx-03", 99, 93, "thermal-throttling")]


@activity.defn
async def run_thermal_diagnostics(node_id: str) -> str:
    """Run a deep diagnostic probe on a node."""
    return f"Diagnostics for {node_id}: all probes nominal."


@activity.defn
async def open_maintenance_ticket(
    node_id: str, reason: str, priority: Literal["P0", "P1", "P2"]
) -> str:
    """Open a maintenance ticket for a node and return the ticket id."""
    ticket_id = f"TCK-{node_id.upper()}-{activity.info().activity_id}"
    activity.logger.info("Opened %s (%s): %s", ticket_id, priority, reason)
    return ticket_id


@dataclass
class TriageRequest:
    prompt: str
    model: str


@workflow.defn
class FleetTriageAgent:
    """The workflow type and agent definition of the recorded run."""

    @workflow.run
    async def run(self, request: TriageRequest) -> str:
        agent = Agent(
            name="GPU fleet triage",
            model=request.model,
            instructions=(
                "You triage a GPU fleet. Check the fleet status first. For every node that is "
                "not healthy, run thermal diagnostics on it, then open exactly one maintenance "
                "ticket whose reason cites the key diagnostic finding. Use the priority the "
                "diagnostics recommend (P0 when the node must be drained). If a ticket is "
                "denied by a human, do not retry it; explain the denial in your summary. Finish "
                "with a one-paragraph summary listing each ticket id you opened."
            ),
            tools=[
                activity_as_tool(
                    get_gpu_fleet_status,
                    start_to_close_timeout=timedelta(seconds=10),
                ),
                activity_as_tool(
                    run_thermal_diagnostics,
                    start_to_close_timeout=timedelta(seconds=60),
                    heartbeat_timeout=timedelta(seconds=10),
                ),
                governed_activity_as_tool(
                    open_maintenance_ticket,
                    start_to_close_timeout=timedelta(seconds=10),
                    approval_timeout=timedelta(days=1),
                ),
            ],
        )
        result = await Runner.run(agent, request.prompt)
        return str(result.final_output)
