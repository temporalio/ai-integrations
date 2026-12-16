"""Tools for the sub-agent tests, in a module workflows import as pass-through.

Like any tool library a workflow imports that way, this code runs outside the
workflow sandbox, so ``current_time`` can read the clock.
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from temporalio.deepagents import TemporalModel, tool_as_activity


@tool
async def current_time() -> str:
    """The current time, which differs between a run and its replay."""
    return datetime.now(timezone.utc).isoformat()


@tool
async def ask_expert(question: str) -> str:
    """Ask the expert model; each call is its own model Activity."""
    reply = await TemporalModel(model="fake:expert").ainvoke([HumanMessage(question)])
    return str(reply.content)


def lookup(key: str) -> str:
    """Look up a distinct value for each key."""
    return f"value-for-{key}"


lookup_activity = tool_as_activity(lookup, start_to_close_timeout=timedelta(seconds=10))
lookup_activity_unset_id = tool_as_activity(
    lookup,
    start_to_close_timeout=timedelta(seconds=10),
    activity_options={"activity_id": None},
)


class RegenerateToolCallIds(AgentMiddleware):
    """Give every tool call a fresh random ID after the model returns.

    Text tool-call parsers such as Deep Agents' Nemotron profile do this in the
    workflow, so the IDs differ between a run and its replay.
    """

    @staticmethod
    def _regenerate(message: Any) -> Any:
        if not isinstance(message, AIMessage) or not message.tool_calls:
            return message
        calls = [{**call, "id": uuid.uuid4().hex} for call in message.tool_calls]
        return message.model_copy(update={"tool_calls": calls})

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        response = await handler(request)
        if isinstance(response, ModelResponse):
            return ModelResponse(
                result=[self._regenerate(m) for m in response.result],
                structured_response=response.structured_response,
            )
        return self._regenerate(response)
