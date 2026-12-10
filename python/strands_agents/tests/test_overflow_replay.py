import asyncio
from collections.abc import AsyncIterable
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from strands.agent.conversation_manager import SummarizingConversationManager
from strands.models import ModelCapabilities
from strands.types.content import Messages
from strands.types.exceptions import ContextWindowOverflowException
from strands.types.streaming import StreamEvent

from temporalio import workflow
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.strands_agents import StrandsPlugin, TemporalAgent
from temporalio.worker import Replayer, Worker
from tests.common import get_activities, load_history
from tests.mock_model import MockModel


class LimitedModel(MockModel):
    async def stream(
        self, messages: Messages, *args: Any, **kwargs: Any
    ) -> AsyncIterable[StreamEvent]:
        if any(
            "text" in block and len(block["text"]) > 3000
            for message in messages
            for block in message["content"]
        ):
            raise ContextWindowOverflowException("Mock model context window overflow")
        async for event in super().stream(messages, *args, **kwargs):
            yield event


def _plugin() -> StrandsPlugin:
    return StrandsPlugin(models={"limited": lambda: LimitedModel(["fit"])})


@workflow.defn
class OverflowWorkflow:
    @workflow.run
    async def run(self) -> str:
        use_new_overflow_recovery = workflow.patched("overflow-truncation")
        agent = TemporalAgent(
            model="limited",
            conversation_manager=SummarizingConversationManager(
                preserve_recent_messages=1,
                pin_first=None if use_new_overflow_recovery else 1,
            ),
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
        try:
            await agent.invoke_async("a" * 4000)
        except ContextWindowOverflowException:
            await asyncio.sleep(0.1)
            return "fallback timer"
        return "model retried"


async def test_replay_preserves_single_prompt_overflow_fallback() -> None:
    # Recorded on Strands 1.63.0 before adding the patch or setting pin_first.
    history = load_history("legacy_overflow_fallback_timer")
    assert get_activities(history) == ["strands_get_model_config", "invoke_model"]
    assert any(
        event.event_type == EventType.EVENT_TYPE_TIMER_STARTED
        for event in history.events
    )
    await Replayer(workflows=[OverflowWorkflow], plugins=[_plugin()]).replay_workflow(
        history
    )


@pytest.mark.skipif(
    not hasattr(ModelCapabilities, "temporary_messages"),
    reason="truncation of the fixture's 4,000-character prompt requires Strands 1.65.0",
)
async def test_new_run_keeps_overflow_truncation(client: Client) -> None:
    task_queue = f"overflow-recovery-{uuid4()}"
    plugin = _plugin()
    async with Worker(
        client, task_queue=task_queue, workflows=[OverflowWorkflow], plugins=[plugin]
    ):
        handle = await client.start_workflow(
            OverflowWorkflow.run, id=task_queue, task_queue=task_queue
        )
        assert await handle.result() == "model retried"

    history = await handle.fetch_history()
    assert get_activities(history) == [
        "strands_get_model_config",
        "invoke_model",
        "invoke_model",
    ]
    await Replayer(workflows=[OverflowWorkflow], plugins=[plugin]).replay_workflow(
        history
    )
