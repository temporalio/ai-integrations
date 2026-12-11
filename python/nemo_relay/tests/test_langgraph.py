"""LangGraph nodes run as separate activities, often on different workers. Without the plugin each
node starts its own Relay trace; with it the run is one trace rooted at the workflow's run id.
"""

from __future__ import annotations

import uuid
from typing import Any

from temporalio.client import Client
from temporalio.langgraph import LangGraphPlugin
from temporalio.nemo_relay import NeMoRelayPlugin
from temporalio.worker import Worker
from tests import langgraph_relay_nodes, langgraph_research_agent
from tests.helpers.relay import RelayEvents
from tests.langgraph_workflows import (
    RELAY_NODES_GRAPH,
    RESEARCH_AGENT_GRAPH,
    RelayNodesWorkflow,
    ResearchAgentWorkflow,
)


def _with_plugins(client: Client, *plugins: Any) -> Client:
    config = client.config()
    config["plugins"] = list(plugins)
    return Client(**config)


async def _run_research_agent(
    client: Client, *relay_plugins: Any
) -> tuple[dict[str, Any], str]:
    """Run the research agent with its ``research`` node on a second task queue."""
    agent_queue, tools_queue = f"agent-{uuid.uuid4()}", f"tools-{uuid.uuid4()}"
    plugged = _with_plugins(
        client,
        *relay_plugins,
        LangGraphPlugin(
            graphs={
                RESEARCH_AGENT_GRAPH: langgraph_research_agent.build_graph(tools_queue)
            }
        ),
    )
    async with (
        Worker(plugged, task_queue=agent_queue, workflows=[ResearchAgentWorkflow]),
        Worker(plugged, task_queue=tools_queue),
    ):
        handle = await plugged.start_workflow(
            ResearchAgentWorkflow.run,
            "one trace?",
            id=f"wf-{uuid.uuid4()}",
            task_queue=agent_queue,
        )
        result = await handle.result()
    return {**result, "tools_queue": tools_queue}, (await handle.describe()).run_id


def _tree(events: RelayEvents, parent: str) -> list[Any]:
    """The scopes under ``parent`` as nested ``[category, name, children]``, in start order."""
    children = sorted(
        (e for e in events.where(scope_category="start") if e["parent_uuid"] == parent),
        key=lambda e: e["timestamp"],
    )
    return [[e["category"], e["name"], _tree(events, e["uuid"])] for e in children]


async def test_without_the_plugin_every_node_starts_its_own_trace(
    client: Client,
) -> None:
    result, run_id = await _run_research_agent(client)
    steps = result["trace"]
    assert [step["node"] for step in steps] == ["plan", "research", "answer"]
    assert len({step["trace_id"] for step in steps}) == 3
    assert run_id not in {step["relay_root"] for step in steps}


async def test_with_the_plugin_nodes_on_two_task_queues_share_one_trace(
    client: Client, relay_events: RelayEvents
) -> None:
    result, run_id = await _run_research_agent(
        client, NeMoRelayPlugin(agent_activities=True)
    )
    steps = result["trace"]
    assert {step["relay_root"] for step in steps} == {run_id}
    # Relay derives the OpenTelemetry trace id from the root, so it is the run id without dashes.
    assert {step["trace_id"] for step in steps} == {run_id.replace("-", "")}

    await relay_events.flush()
    assert _tree(relay_events, run_id) == [
        [
            "agent",
            "RunActivity:research-agent.plan",
            [["function", "plan", [["llm", "nim", []]]]],
        ],
        [
            "agent",
            "RunActivity:research-agent.research",
            [["function", "research", [["tool", "search", []], ["llm", "nim", []]]]],
        ],
        [
            "agent",
            "RunActivity:research-agent.answer",
            [["function", "answer", [["llm", "nim", []]]]],
        ],
    ]
    research = relay_events.where(
        scope_category="start", name="RunActivity:research-agent.research"
    )
    assert research[0]["metadata"]["temporal.task_queue"] == result["tools_queue"]


async def test_relays_own_langgraph_integration_records_under_the_activity_scopes(
    client: Client, relay_events: RelayEvents
) -> None:
    plugged = _with_plugins(
        client,
        NeMoRelayPlugin(agent_activities=True),
        LangGraphPlugin(
            graphs={RELAY_NODES_GRAPH: langgraph_relay_nodes.build_graph()}
        ),
    )
    task_queue = f"nodes-{uuid.uuid4()}"
    async with Worker(plugged, task_queue=task_queue, workflows=[RelayNodesWorkflow]):
        handle = await plugged.start_workflow(
            RelayNodesWorkflow.run,
            "what now?",
            id=f"wf-{uuid.uuid4()}",
            task_queue=task_queue,
        )
        assert await handle.result() == "It is sunny in Paris."
    run_id = (await handle.describe()).run_id

    await relay_events.flush()
    chain = [
        "agent",
        "RunnableSequence",
        [["agent", "normalize", []], ["agent", "draft-plan", []]],
    ]
    model = ["agent", "model", [["llm", "fake-nemotron", []]]]
    tools = ["agent", "tools", [["tool", "get_weather", []]]]
    assert _tree(relay_events, run_id) == [
        ["agent", "RunActivity:relay-nodes.chain", [chain]],
        ["agent", "RunActivity:relay-nodes.tools", [["tool", "get_weather", []]]],
        [
            "agent",
            "RunActivity:relay-nodes.agent",
            [["agent", "LangGraph", [model, tools, model]]],
        ],
    ]
