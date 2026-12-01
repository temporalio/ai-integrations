"""Workflows for the LangGraph tests.

They live apart from the graphs so the workflow sandbox never imports ``nemo_relay``.
"""

from __future__ import annotations

from typing import Any

from temporalio import workflow
from temporalio.langgraph import graph

with workflow.unsafe.imports_passed_through():
    from langchain_core.messages import HumanMessage

RESEARCH_AGENT_GRAPH = "research-agent"
RELAY_NODES_GRAPH = "relay-nodes"


@workflow.defn
class ResearchAgentWorkflow:
    """Runs the three-node graph from ``langgraph_research_agent``."""

    @workflow.run
    async def run(self, question: str) -> dict[str, Any]:
        app = graph(RESEARCH_AGENT_GRAPH).compile()
        return await app.ainvoke({"question": question, "trace": []})


@workflow.defn
class RelayNodesWorkflow:
    """Runs the graph from ``langgraph_relay_nodes``."""

    @workflow.run
    async def run(self, question: str) -> str:
        app = graph(RELAY_NODES_GRAPH).compile()
        first = HumanMessage(content=question, id=str(workflow.uuid4()))
        out = await app.ainvoke({"messages": [first]})
        return str(out["messages"][-1].content)
