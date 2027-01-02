from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.outputs import GenerationChunk

from temporalio.deepagents import TopicPublisher


class StreamingLLM(FakeListLLM):
    fail: bool = False

    async def _astream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[GenerationChunk]:
        assert run_manager is not None
        for text in ("a", "b"):
            chunk = GenerationChunk(text=text)
            await run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk
        if self.fail:
            raise ValueError("model failed")


@pytest.mark.parametrize("fail", [False, True])
async def test_text_model_callback_events(fail: bool) -> None:
    events: list[dict[str, Any]] = []

    class Topic:
        publish = events.append

    class Stream:
        def topic(self, name: str) -> Topic:
            assert name == "events"
            return Topic()

    handler = TopicPublisher("events")(Stream())  # type: ignore[arg-type]
    run_id = uuid4()
    model = StreamingLLM(responses=["ab"], fail=fail)

    async def consume() -> list[str]:
        return [
            chunk
            async for chunk in model.astream(
                "prompt",
                config={
                    "callbacks": [handler],
                    "run_name": "text-model",
                    "run_id": run_id,
                },
            )
        ]

    if fail:
        with pytest.raises(ValueError, match="model failed"):
            await consume()
    else:
        assert await consume() == ["a", "b"]
    assert events == [
        {"event": "model_start", "name": "text-model"},
        {"event": "token", "name": "text-model", "text": "a"},
        {"event": "token", "name": "text-model", "text": "b"},
        {"event": "model_error" if fail else "model_end", "name": "text-model"},
    ]
    handler.on_llm_error(ValueError(), run_id=run_id)
    assert len(events) == 4
