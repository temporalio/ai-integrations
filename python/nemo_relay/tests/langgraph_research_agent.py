"""A three-node LangGraph agent whose nodes record their work with NeMo Relay.

``plan`` and ``answer`` run on the workflow's task queue. ``research`` runs on a second task queue,
the way a tool or GPU step would. Every node opens a Relay scope and calls a model through Relay's
managed LLM pipeline; ``research`` also calls a tool through Relay's managed tool pipeline. The
model and the tool are stand-ins.

Each node also reports the trace id Relay gives it. When nothing carries Relay's context between
activities, every node reports a different one.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any

import nemo_relay
from langgraph.graph import (  # pyright: ignore[reportMissingTypeStubs]
    END,
    START,
    StateGraph,
)
from nemo_relay import ScopeType, llm, scope, tools
from typing_extensions import TypedDict

MODEL = "nvidia/nemotron-stand-in"


class State(TypedDict):
    question: str
    plan: str
    findings: list[str]
    answer: str
    # One entry per node: where it ran and which Relay trace it joined.
    trace: list[dict[str, Any]]


async def _stand_in_model(request: nemo_relay.LLMRequest) -> dict[str, Any]:
    """Answers like a NIM or any other OpenAI-compatible chat completion endpoint."""
    content: Any = request.content
    prompt = content["messages"][-1]["content"]
    words = len(prompt.split())
    return {
        "model": content["model"],
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": f"[model] {prompt[:60]}"},
            }
        ],
        "usage": {
            "prompt_tokens": words,
            "completion_tokens": 6,
            "total_tokens": words + 6,
        },
    }


async def _call_model(prompt: str) -> str:
    request = nemo_relay.LLMRequest(
        {}, {"model": MODEL, "messages": [{"role": "user", "content": prompt}]}
    )
    response: Any = await llm.execute("nim", request, _stand_in_model, model_name=MODEL)
    return str(response["choices"][0]["message"]["content"])


async def _search(args: Any) -> nemo_relay.ToolExecutionResult:
    return nemo_relay.ToolExecutionResult(
        {"hits": [f"doc about {args['query']}", "second doc"]}
    )


def _where() -> dict[str, Any]:
    """Which Relay trace this node is part of, and which process ran it."""
    context = nemo_relay.capture_propagation_context()
    return {
        "worker_pid": os.getpid(),
        "trace_id": nemo_relay.capture_traceparent().split("-")[1],
        "relay_root": context.root_uuid,
    }


async def plan(state: State) -> dict[str, Any]:
    with scope.scope("plan", ScopeType.Function, input={"question": state["question"]}):
        text = await _call_model(f"Plan how to answer: {state['question']}")
        return {
            "plan": text,
            "trace": [*state.get("trace", []), {"node": "plan", **_where()}],
        }


async def research(state: State) -> dict[str, Any]:
    with scope.scope("research", ScopeType.Function, input={"plan": state["plan"]}):
        found: Any = await tools.execute(
            "search", {"query": state["question"]}, _search
        )
        summary = await _call_model(f"Summarize: {found.result['hits']}")
        trace = [*state.get("trace", []), {"node": "research", **_where()}]
        return {"findings": [summary], "trace": trace}


async def answer(state: State) -> dict[str, Any]:
    with scope.scope(
        "answer", ScopeType.Function, input={"findings": [*state["findings"]]}
    ):
        text = await _call_model(
            f"Answer {state['question']} using {state['findings']}"
        )
        return {
            "answer": text,
            "trace": [*state.get("trace", []), {"node": "answer", **_where()}],
        }


def build_graph(tools_task_queue: str) -> StateGraph[State]:
    activity = {
        "execute_in": "activity",
        "start_to_close_timeout": timedelta(seconds=30),
    }
    g = StateGraph(State)
    g.add_node("plan", plan, metadata=activity)
    # A different worker: nothing but the Temporal header links this node to the other two.
    g.add_node(
        "research", research, metadata={**activity, "task_queue": tools_task_queue}
    )
    g.add_node("answer", answer, metadata=activity)
    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_edge("research", "answer")
    g.add_edge("answer", END)
    return g
