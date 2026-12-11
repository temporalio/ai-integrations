"""Tools for the sub-agent tests, in a module workflows import as pass-through.

Like any tool library a workflow imports that way, this code runs outside the
workflow sandbox, so ``current_time`` can read the clock.
"""

from datetime import datetime, timezone

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from temporalio.deepagents import TemporalModel


@tool
async def current_time() -> str:
    """The current time, which differs between a run and its replay."""
    return datetime.now(timezone.utc).isoformat()


@tool
async def ask_expert(question: str) -> str:
    """Ask the expert model; each call is its own model Activity."""
    reply = await TemporalModel(model="fake:expert").ainvoke([HumanMessage(question)])
    return str(reply.content)
