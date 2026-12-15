"""A graph whose nodes use NeMo Relay's own LangGraph integration the way Relay's guide shows it:
``NemoRelayCallbackHandler``, ``create_tool_node`` and a LangChain agent with ``NemoRelayMiddleware``.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.graph import (  # pyright: ignore[reportMissingTypeStubs]
    END,
    START,
    MessagesState,
    StateGraph,
)
from nemo_relay.integrations.langgraph import (
    NemoRelayCallbackHandler,
    NemoRelayMiddleware,
    create_tool_node,
)

from temporalio.common import RetryPolicy


@tool
def get_weather(location: str) -> str:
    """Return the weather for a location."""
    return f"Sunny in {location}"


def _normalize(inputs: dict[str, str]) -> str:
    return inputs["q"].upper()


def _draft_plan(topic: str) -> str:
    return f"plan for {topic}"


class FakeModel(GenericFakeChatModel):
    """A scripted chat model that accepts tools and has a name for Relay to record."""

    model: str = "fake-nemotron"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


async def chain_node(state: MessagesState) -> dict[str, Any]:
    """A runnable chain, with Relay's callback handler passed in the call's config."""
    chain = RunnableLambda(_normalize, name="normalize") | RunnableLambda(
        _draft_plan, name="draft-plan"
    )
    await chain.ainvoke(
        {"q": str(state["messages"][-1].content)},
        config={"callbacks": [NemoRelayCallbackHandler()]},
    )
    call = {"name": "get_weather", "args": {"location": "Boston"}, "id": "call-1"}
    return {"messages": [AIMessage(content="", tool_calls=[call], id="ai-1")]}


async def agent_node(
    state: MessagesState,  # pyright: ignore[reportUnusedParameter]
) -> dict[str, Any]:
    """A whole LangChain agent (model call, tool call, model call) inside one activity."""
    call = {"name": "get_weather", "args": {"location": "Paris"}, "id": "call-2"}
    model = FakeModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content="It is sunny in Paris."),
            ]
        )
    )
    agent = create_agent(
        model=model, tools=[get_weather], middleware=[NemoRelayMiddleware()]
    )
    out = await agent.ainvoke(
        {"messages": [HumanMessage(content="weather in Paris?", id="h-2")]},
        config={"callbacks": [NemoRelayCallbackHandler()]},
    )
    return {"messages": [AIMessage(content=out["messages"][-1].content, id="ai-final")]}


def build_graph() -> StateGraph[MessagesState]:
    activity = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=30),
        "retry_policy": RetryPolicy(maximum_attempts=1),
    }
    g = StateGraph(MessagesState)
    g.add_node("chain", chain_node, metadata=activity)
    # Relay's managed ToolNode, as an activity node.
    g.add_node("tools", create_tool_node([get_weather]), metadata=activity)
    g.add_node("agent", agent_node, metadata=activity)
    g.add_edge(START, "chain")
    g.add_edge("chain", "tools")
    g.add_edge("tools", "agent")
    g.add_edge("agent", END)
    return g
