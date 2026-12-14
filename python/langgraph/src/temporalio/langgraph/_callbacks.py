"""Worker-side callbacks that publish LangChain events to a WorkflowStream."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from threading import get_ident
from typing import Any, TypeVar
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, GenerationChunk, LLMResult

from temporalio.contrib.workflow_streams import TopicHandle, WorkflowStreamClient

CallbackFactory = Callable[[WorkflowStreamClient], BaseCallbackHandler]
_T = TypeVar("_T")


@dataclass(frozen=True)
class TopicPublisher:
    """Build an Activity-local callback that publishes model and tool events."""

    topic: str

    def __call__(self, stream: WorkflowStreamClient) -> BaseCallbackHandler:
        """Create a handler for the current Activity's stream client."""
        return _TopicHandler(stream.topic(self.topic))


class _TopicHandler(BaseCallbackHandler):
    run_inline = True

    def __init__(self, topic: TopicHandle[dict[str, Any]]) -> None:
        self._topic = topic
        self._loop = asyncio.get_running_loop()
        self._thread = get_ident()
        self._names: dict[UUID, str] = {}
        self._active = True

    def tap_output_aiter(
        self, _run_id: UUID, output: AsyncIterator[_T]
    ) -> AsyncIterator[_T]:
        # LangChain recognizes these methods as streaming interest on ainvoke.
        return output

    def tap_output_iter(self, _run_id: UUID, output: Iterator[_T]) -> Iterator[_T]:
        return output

    def _publish(self, event: str, name: str, **fields: Any) -> None:
        if not self._active:
            return
        item = {"event": event, "name": name, **fields}
        if get_ident() == self._thread:
            self._publish_if_active(item)
        else:
            self._loop.call_soon_threadsafe(self._publish_if_active, item)

    def _publish_if_active(self, item: dict[str, Any]) -> None:
        if self._active:
            self._topic.publish(item)

    def close(self) -> None:
        self._active = False

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = str(kwargs.get("name") or (serialized or {}).get("name") or "model")
        self._names[run_id] = name
        self._publish("model_start", name)

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        text = chunk.message.text if isinstance(chunk, ChatGenerationChunk) else ""
        if text and (name := self._names.get(run_id)) is not None:
            self._publish("token", name, text=text)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        if (name := self._names.pop(run_id, None)) is not None:
            self._publish("model_end", name)

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if (name := self._names.pop(run_id, None)) is not None:
            self._publish("model_error", name)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = str(kwargs.get("name") or serialized.get("name") or "tool")
        self._names[run_id] = name
        self._publish("tool_start", name)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if (name := self._names.pop(run_id, None)) is not None:
            self._publish("tool_end", name)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if (name := self._names.pop(run_id, None)) is not None:
            self._publish("tool_error", name)


@asynccontextmanager
async def activity_callbacks(
    factories: Sequence[CallbackFactory], batch_interval: timedelta
) -> AsyncGenerator[tuple[WorkflowStreamClient, list[BaseCallbackHandler]], None]:
    """Open an Activity stream and create its callback handlers."""
    async with WorkflowStreamClient.from_within_activity(
        batch_interval=batch_interval
    ) as stream:
        handlers = [factory(stream) for factory in factories]
        try:
            yield stream, handlers
        finally:
            # Cancellation can leave a synchronous call running while the SDK
            # drains its final batches. Stop accepting built-in events first.
            for handler in handlers:
                if isinstance(handler, _TopicHandler):
                    handler.close()
