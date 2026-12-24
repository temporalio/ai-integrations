"""Model Activity input decoding for existing json/plain payloads (#816)."""

import json
from datetime import timedelta
from typing import Any

import pytest
from agents import ModelSettings

from temporalio.api.common.v1 import Payload
from temporalio.openai_agents import OpenAIPayloadConverter
from temporalio.openai_agents._invoke_model_activity import (
    ActivityModelInput,
    ModelTracingInput,
    StreamingActivityModelInput,
)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "model_input",
    [
        "Run tools.",
        [
            {"role": "user", "content": [{"type": "input_text", "text": "Run tools."}]},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "fetch",
                "arguments": "{}",
                # Chat Completions adds provider_data. Revalidating against the
                # Responses item union drops it, a regression signal without a timer.
                "provider_data": {"model": "gpt-5-mini"},
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "x" * 300_000,
            },
        ],
    ],
    ids=["text", "tool-history"],
)
def test_model_activity_decodes_existing_input(
    streaming: bool, model_input: str | list[dict[str, Any]]
):
    raw: dict[str, Any] = {"input": model_input, "model_settings": {}, "tracing": 0}
    if streaming:
        raw.update(streaming_topic="agent-model-events", streaming_batch_interval=0.1)
    payload = Payload(
        metadata={"encoding": b"json/plain"}, data=json.dumps(raw).encode()
    )
    input_type = StreamingActivityModelInput if streaming else ActivityModelInput
    (decoded,) = OpenAIPayloadConverter().from_payloads([payload], [input_type])

    assert decoded["input"] == model_input
    assert isinstance(decoded["model_settings"], ModelSettings)
    assert decoded["tracing"] is ModelTracingInput.DISABLED
    if streaming:
        assert decoded["streaming_batch_interval"] == timedelta(milliseconds=100)
