"""Integration tests for the Google Gemini SDK Temporal integration.

Tests cover:
- Basic generate_content through workflow
- Tool calling via activity_as_tool (single arg, multi arg, class method,
  callable class)
- Workflow method as a plain tool (runs in-workflow, not as an activity)
- Tool failure propagation
- Multiple sequential tool calls with arg verification
- Batched streaming via generate_content_stream
- Per-request http_options propagation
- File upload (str path + io.BytesIO) and download via TemporalAsyncFiles
- File search store upload via TemporalAsyncFileSearchStores
- Multi-turn chat via client.chats
- TemporalAsyncClient wiring (files, file_search_stores)
- _TemporalApiClient edge cases (sync raises)
- activity_as_tool validation and metadata preservation
- TemporalAsyncClient configuration
- Interactions API (create, batched streaming, get, cancel, delete)
- Managed agents (create, get, list, delete); webhooks unsupported
- Error classification: permanent 4xx fails fast, transient statuses stay retryable
"""

import asyncio
import base64
import functools
import importlib.metadata
import inspect
import io
import json
import threading
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, NamedTuple, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import Client as GeminiClient
from google.genai import types
from google.genai.interactions import (
    Agent,  # pyright: ignore[reportPrivateImportUsage]
    InteractionSSEEvent,
)
from google.genai.types import HttpResponse as SdkHttpResponse

from temporalio import activity, workflow
from temporalio.client import Client, WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError, CancelledError
from temporalio.google_genai import (
    GoogleGenAIError,
    GoogleGenAIPlugin,
    activity_as_tool,
)
from temporalio.google_genai._compat import Interaction
from temporalio.google_genai._models import (
    _GeminiApiRequest,
    _GeminiApiResponse,
    _GeminiApiStreamedResponse,
    _GeminiDownloadFileRequest,
    _GeminiInteractionIdRequest,
    _GeminiInteractionRequest,
    _GeminiInteractionStreamedResponse,
    _GeminiRegisterFilesRequest,
    _GeminiUploadFileRequest,
    _GeminiUploadToFileSearchStoreRequest,
)
from temporalio.google_genai._temporal_api_client import (
    _TemporalApiClient,
)
from temporalio.google_genai._temporal_async_client import (
    TemporalAsyncClient,
    _closure_if_bound_method,
    _wrap_bound_method_tools,
)
from temporalio.google_genai._temporal_file_search_stores import (
    TemporalAsyncFileSearchStores,
)
from temporalio.google_genai._temporal_files import (
    TemporalAsyncFiles,
)
from temporalio.google_genai._temporal_interactions import _deserialize
from temporalio.testing import ActivityEnvironment
from temporalio.worker import Replayer
from temporalio.workflow import ActivityConfig
from tests.helpers import new_worker

# ---------------------------------------------------------------------------
# Mock response helpers
# ---------------------------------------------------------------------------


def make_text_response(text: str) -> str:
    """Build a JSON body string for a simple text response."""
    return json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": text}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 10,
            },
        }
    )


def make_function_call_response(fn_name: str, args: dict) -> str:
    """Build a JSON body string for a function-call response."""
    return json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": {"name": fn_name, "args": args}}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 15,
            },
        }
    )


INTERACTION_ID = "interactions/test-123"


def make_interaction_dict(status: str = "completed") -> dict[str, Any]:
    """Build a minimal Interaction dict as the API would return it."""
    return {"id": INTERACTION_ID, "object": "interaction", "status": status}


def make_interaction_sse_events() -> list[dict[str, Any]]:
    """Build a minimal SSE event sequence for a streamed interaction."""
    return [
        {
            "event_type": "interaction.created",
            "interaction": make_interaction_dict(status="in_progress"),
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "Hello "},
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "world"},
        },
        {"event_type": "interaction.completed", "interaction": make_interaction_dict()},
    ]


def make_agent_dict(agent_id: str = "test-agent") -> dict[str, Any]:
    """Build a minimal managed-agent dict as the API would return it."""
    return {"id": agent_id, "system_instruction": "Be helpful."}


# ---------------------------------------------------------------------------
# Tool call tracker — records every tool invocation for assertion
# ---------------------------------------------------------------------------


class ToolCallTracker:
    """Tracks tool invocations across activities and workflow methods.

    Each tool appends (name, args_dict) to ``calls`` so tests can assert
    exactly which tools were called, in what order, with what arguments.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    @activity.defn
    async def get_weather(self, city: str) -> str:
        """Get the weather for a given city."""
        self.calls.append(("get_weather", {"city": city}))
        return f"Weather in {city}: Sunny, 20C"

    @activity.defn
    async def get_weather_country(self, city: str, country: str) -> str:
        """Get the weather for a given city in a country."""
        self.calls.append(("get_weather_country", {"city": city, "country": country}))
        return f"Weather in {city}, {country}: Rainy, 15C"

    @activity.defn
    async def get_weather_failure(self, city: str) -> str:
        """Activity that always fails."""
        self.calls.append(("get_weather_failure", {"city": city}))
        raise ApplicationError("Weather service unavailable", non_retryable=True)


@activity.defn
class TrackParcel:
    """Parcel tracking for one carrier."""

    def __init__(self, carrier: str) -> None:
        self.carrier = carrier
        self.calls: list[str] = []

    async def __call__(self, parcel_id: str) -> str:
        """Track a parcel."""
        self.calls.append(parcel_id)
        return f"Parcel {parcel_id} is with {self.carrier}"


@activity.defn
class TagParcel:
    """Tag a parcel."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    # A quoted annotation, as `from __future__ import annotations` makes.
    async def __call__(self, parcel_id: "str") -> "str":
        self.calls.append(parcel_id)
        return f"Parcel {parcel_id} is tagged"


# ---------------------------------------------------------------------------
# Test helper: tracking gemini_api_client_async_request activity
# ---------------------------------------------------------------------------


class GeminiApiCallTracker:
    """A test replacement for the gemini_api_client activities.

    Records every ``_GeminiApiRequest`` received and returns canned
    ``_GeminiApiResponse`` bodies in order.  After the workflow completes,
    inspect ``requests`` to verify exactly what the integration sent.

    For streamed requests, the mock response is split into per-line chunks
    to simulate multiple streamed chunks.

    The real ``GoogleGenAIPlugin`` is still used for its data converter, sandbox
    passthrough, and workflow runner configuration — only its activity
    registration is suppressed so this tracker can take its place.
    """

    def __init__(self, mock_responses: list[str]) -> None:
        self._mock_responses = mock_responses
        self.requests: list[_GeminiApiRequest] = []
        self.file_upload_requests: list[_GeminiUploadFileRequest] = []
        self.file_download_requests: list[_GeminiDownloadFileRequest] = []
        self.file_search_store_upload_requests: list[
            _GeminiUploadToFileSearchStoreRequest
        ] = []
        self.interaction_requests: list[_GeminiInteractionRequest] = []
        self.interaction_id_requests: list[_GeminiInteractionIdRequest] = []
        self._call_index = 0

    def _next_response(self, req: _GeminiApiRequest) -> str:
        self.requests.append(req)
        idx = self._call_index
        self._call_index += 1
        if idx >= len(self._mock_responses):
            raise ApplicationError(
                f"No more mock responses (called {idx + 1} times, "
                f"have {len(self._mock_responses)})",
                non_retryable=True,
            )
        return self._mock_responses[idx]

    @activity.defn
    async def gemini_api_client_async_request(
        self, req: _GeminiApiRequest
    ) -> _GeminiApiResponse:
        return _GeminiApiResponse(
            headers={"content-type": "application/json"},
            body=self._next_response(req),
        )

    @activity.defn
    async def gemini_api_client_async_request_streamed(
        self, req: _GeminiApiRequest
    ) -> _GeminiApiStreamedResponse:
        body = self._next_response(req)
        # Split the response text into word-level chunks so tests can
        # verify that multiple chunks are yielded back to the workflow.
        parsed = json.loads(body)
        full_text = (
            parsed.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        words = full_text.split()
        chunks = []
        for word in words:
            chunks.append(
                _GeminiApiResponse(
                    headers={"content-type": "application/json"},
                    body=make_text_response(word),
                )
            )
        return _GeminiApiStreamedResponse(chunks=chunks)

    @activity.defn
    async def gemini_files_upload(self, req: _GeminiUploadFileRequest) -> types.File:
        self.file_upload_requests.append(req)
        return types.File(
            name="files/test-uploaded-file",
            uri="https://fake.uri/files/test-uploaded-file",
            size_bytes=len(base64.b64decode(req.file_base64)) if req.file_base64 else 0,
        )

    @activity.defn
    async def gemini_files_download(self, req: _GeminiDownloadFileRequest) -> bytes:
        self.file_download_requests.append(req)
        return b"fake file content"

    @activity.defn
    async def gemini_file_search_stores_upload(
        self, req: _GeminiUploadToFileSearchStoreRequest
    ) -> types.UploadToFileSearchStoreOperation:
        self.file_search_store_upload_requests.append(req)
        return types.UploadToFileSearchStoreOperation.model_validate(
            {"name": "operations/test-op"}
        )

    @activity.defn
    async def gemini_interactions_create(
        self, req: _GeminiInteractionRequest
    ) -> dict[str, Any]:
        self.interaction_requests.append(req)
        return make_interaction_dict()

    @activity.defn
    async def gemini_interactions_create_streamed(
        self, req: _GeminiInteractionRequest
    ) -> _GeminiInteractionStreamedResponse:
        self.interaction_requests.append(req)
        return _GeminiInteractionStreamedResponse(events=make_interaction_sse_events())

    @activity.defn
    async def gemini_interactions_get(
        self, req: _GeminiInteractionIdRequest
    ) -> dict[str, Any]:
        self.interaction_id_requests.append(req)
        return make_interaction_dict()

    @activity.defn
    async def gemini_interactions_get_streamed(
        self, req: _GeminiInteractionIdRequest
    ) -> _GeminiInteractionStreamedResponse:
        self.interaction_id_requests.append(req)
        return _GeminiInteractionStreamedResponse(events=make_interaction_sse_events())

    @activity.defn
    async def gemini_interactions_delete(self, req: _GeminiInteractionIdRequest) -> Any:
        self.interaction_id_requests.append(req)
        return {"deleted": True}

    @activity.defn
    async def gemini_interactions_cancel(
        self, req: _GeminiInteractionIdRequest
    ) -> dict[str, Any]:
        self.interaction_id_requests.append(req)
        return make_interaction_dict(status="cancelled")

    @activity.defn
    async def gemini_agents_create(
        self, req: _GeminiInteractionRequest
    ) -> dict[str, Any]:
        self.interaction_requests.append(req)
        return make_agent_dict(req.params.get("id", "test-agent"))

    @activity.defn
    async def gemini_agents_list(
        self, req: _GeminiInteractionRequest
    ) -> dict[str, Any]:
        self.interaction_requests.append(req)
        return {"agents": [make_agent_dict()], "next_page_token": "next-tok"}

    @activity.defn
    async def gemini_agents_get(
        self, req: _GeminiInteractionIdRequest
    ) -> dict[str, Any]:
        self.interaction_id_requests.append(req)
        return make_agent_dict(req.id)

    @activity.defn
    async def gemini_agents_delete(
        self, req: _GeminiInteractionIdRequest
    ) -> dict[str, Any]:
        self.interaction_id_requests.append(req)
        return {"id": req.id, "deleted": True}


def apply_plugin(
    client: Client, mock_responses: list[str]
) -> tuple[Client, GeminiApiCallTracker]:
    """Create a real GoogleGenAIPlugin whose activities include a tracking fake.

    Monkey-patches ``GeminiApiCaller.activities`` so that when the plugin
    constructs itself, it registers our tracking activity instead of
    the real ones.  Everything else — data converter, sandbox passthrough,
    workflow runner — is the real plugin code.

    Returns the configured Temporal client and the tracker.
    """
    from temporalio.google_genai._gemini_activity import GeminiApiCaller

    tracker = GeminiApiCallTracker(mock_responses)
    original_activities = GeminiApiCaller.activities
    GeminiApiCaller.activities = lambda self: [  # type: ignore[method-assign]
        tracker.gemini_api_client_async_request,
        tracker.gemini_api_client_async_request_streamed,
        tracker.gemini_files_upload,
        tracker.gemini_files_download,
        tracker.gemini_file_search_stores_upload,
        tracker.gemini_interactions_create,
        tracker.gemini_interactions_create_streamed,
        tracker.gemini_interactions_get,
        tracker.gemini_interactions_get_streamed,
        tracker.gemini_interactions_delete,
        tracker.gemini_interactions_cancel,
        tracker.gemini_agents_create,
        tracker.gemini_agents_list,
        tracker.gemini_agents_get,
        tracker.gemini_agents_delete,
    ]
    try:
        gemini = GeminiClient(api_key="fake-test-key")
        plugin = GoogleGenAIPlugin(gemini)
    finally:
        GeminiApiCaller.activities = original_activities  # type: ignore[method-assign]

    config = client.config()
    config["plugins"] = [plugin]
    return Client(**config), tracker


# ---------------------------------------------------------------------------
# Workflows
# ---------------------------------------------------------------------------


@workflow.defn
class SimpleGenerateWorkflow:
    """Workflow that does a simple generate_content call."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text or ""


@workflow.defn
class SingleArgToolWorkflow:
    """Workflow that uses activity_as_tool for a single-arg tool."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    activity_as_tool(
                        ToolCallTracker.get_weather,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                        ),
                    ),
                ],
            ),
        )
        return response.text or ""


@workflow.defn
class MultiArgToolWorkflow:
    """Workflow with multi-arg tool."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    activity_as_tool(
                        ToolCallTracker.get_weather_country,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                        ),
                    ),
                ],
            ),
        )
        return response.text or ""


@workflow.defn
class ToolFailureWorkflow:
    """Workflow with a tool that always fails."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    activity_as_tool(
                        ToolCallTracker.get_weather_failure,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                            retry_policy=RetryPolicy(maximum_attempts=1),
                        ),
                    ),
                ],
            ),
        )
        return response.text or ""


@workflow.defn
class MultipleToolsWorkflow:
    """Workflow with multiple tools that are called in sequence."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    activity_as_tool(
                        ToolCallTracker.get_weather,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                        ),
                    ),
                    activity_as_tool(
                        ToolCallTracker.get_weather_country,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                        ),
                    ),
                    activity_as_tool(
                        TrackParcel,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                            retry_policy=RetryPolicy(maximum_attempts=1),
                        ),
                    ),
                    activity_as_tool(
                        TagParcel,
                        activity_config=ActivityConfig(
                            start_to_close_timeout=timedelta(seconds=10),
                            retry_policy=RetryPolicy(maximum_attempts=1),
                        ),
                    ),
                ],
            ),
        )
        return response.text or ""


@workflow.defn
class WorkflowMethodToolWorkflow:
    """Workflow that passes a plain method as a tool (runs in-workflow, not as an activity)."""

    def __init__(self) -> None:
        self.tool_calls: list[tuple[str, dict]] = []

    @workflow.run
    async def run(self, prompt: str) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[self.lookup_city],
            ),
        )
        return response.text or ""

    async def lookup_city(self, city: str) -> str:
        """Look up info about a city."""
        self.tool_calls.append(("lookup_city", {"city": city}))
        return f"{city} is a great place to visit"

    @workflow.query
    def get_tool_calls(self) -> list[tuple[str, dict]]:
        return self.tool_calls


@workflow.defn
class StreamedGenerateWorkflow:
    """Workflow that uses generate_content_stream."""

    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        client = TemporalAsyncClient()
        chunks: list[str] = []
        async for chunk in await client.models.generate_content_stream(
            model="gemini-2.5-flash",
            contents=prompt,
        ):
            if chunk.text:
                chunks.append(chunk.text)
        return chunks


@workflow.defn
class HttpOptionsWorkflow:
    """Workflow that passes per-request http_options through generate_content."""

    @workflow.run
    async def run(self, prompt: str, http_options: types.HttpOptionsDict) -> str:
        client = TemporalAsyncClient()
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions.model_validate(http_options),
            ),
        )
        return response.text or ""


# FullIntegrationWorkflow's TemporalAsyncClient activity_config, by name.
_FULL_INTEGRATION_CONFIGS: dict[str, ActivityConfig | None] = {
    "none": None,
    "no-heartbeat-timeout": ActivityConfig(
        start_to_close_timeout=timedelta(seconds=60)
    ),
    "heartbeat-off": ActivityConfig(
        start_to_close_timeout=timedelta(seconds=60), heartbeat_timeout=None
    ),
    "heartbeat-1s": ActivityConfig(
        start_to_close_timeout=timedelta(seconds=60),
        heartbeat_timeout=timedelta(seconds=1),
        retry_policy=RetryPolicy(maximum_attempts=1),
    ),
}


@workflow.defn
class FullIntegrationWorkflow:
    """Exercises every activity path in a single workflow run.

    Uses the real GoogleGenAIPlugin activities (not the tracker), so this
    tests the actual activity implementations end-to-end with a mocked
    genai.Client.
    """

    @workflow.run
    async def run(self, prompt: str, activity_config: str = "none") -> dict[str, Any]:
        client = TemporalAsyncClient(
            activity_config=_FULL_INTEGRATION_CONFIGS[activity_config]
        )
        results: dict[str, Any] = {}

        # 1. generate_content (async_request activity)
        response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        results["generate"] = response.text or ""

        # 2. generate_content_stream (async_request_streamed activity)
        chunks: list[str] = []
        async for chunk in await client.models.generate_content_stream(
            model="gemini-2.5-flash",
            contents=prompt,
        ):
            if chunk.text:
                chunks.append(chunk.text)
        results["stream_chunks"] = chunks

        # 3. files.upload (gemini_files_upload activity)
        uploaded = await client.files.upload(
            file="/tmp/fake.txt",
            config=types.UploadFileConfig(display_name="Integration Test"),
        )
        results["upload_name"] = uploaded.name or ""

        # 4. files.download (gemini_files_download activity)
        data = await client.files.download(file="files/some-file")
        results["download"] = data.decode() if isinstance(data, bytes) else str(data)

        # 5. file_search_stores.upload_to_file_search_store activity
        store_name = "fileSearchStores/test"
        op = await client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store_name,
            file="/tmp/doc.txt",
        )
        results["fss_upload_op"] = op.name or ""

        # 6. generate_content grounded with file_search tool (RAG query)
        rag_response = await client.models.generate_content(
            model="gemini-2.5-flash",
            contents="What does the document say?",
            config=types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        file_search=types.FileSearch(
                            file_search_store_names=[store_name],
                        ),
                    ),
                ],
            ),
        )
        results["rag"] = rag_response.text or ""

        # 7. Clean up the file search store
        await client.file_search_stores.delete(
            name=store_name,
            config=types.DeleteFileSearchStoreConfig(force=True),
        )
        results["store_deleted"] = True

        # 8. interactions.create (gemini_interactions_create activity)
        interaction = await client.interactions.create(
            model="gemini-2.5-flash",
            input=prompt,
        )
        assert isinstance(interaction, Interaction)
        results["interaction_id"] = interaction.id

        # 9. interactions.create streamed (gemini_interactions_create_streamed)
        stream = await client.interactions.create(
            model="gemini-2.5-flash",
            input=prompt,
            stream=True,
        )
        assert not isinstance(stream, Interaction)
        event_types: list[str] = []
        async with stream:
            async for event in stream:
                event_types.append(event.event_type)
        results["interaction_events"] = event_types

        # 10. agents.create (gemini_agents_create activity)
        agent = await client.agents.create(
            id="test-agent",
            system_instruction="Be helpful.",
        )
        results["agent_id"] = agent.id

        return results


@workflow.defn
class FileUploadStrWorkflow:
    """Workflow that uploads a file via str path."""

    @workflow.run
    async def run(self, file_path: str) -> str:
        client = TemporalAsyncClient()
        uploaded = await client.files.upload(
            file=file_path,
            config=types.UploadFileConfig(
                display_name="Test File",
                mime_type="text/plain",
            ),
        )
        return uploaded.name or ""


@workflow.defn
class FileUploadBytesWorkflow:
    """Workflow that uploads a file via io.BytesIO."""

    @workflow.run
    async def run(self, data: bytes) -> str:
        client = TemporalAsyncClient()
        uploaded = await client.files.upload(
            file=io.BytesIO(data),
            config=types.UploadFileConfig(
                display_name="Bytes File",
                mime_type="text/plain",
            ),
        )
        return uploaded.name or ""


@workflow.defn
class FileDownloadWorkflow:
    """Workflow that downloads a file by name."""

    @workflow.run
    async def run(self, file_name: str) -> bytes:
        client = TemporalAsyncClient()
        return await client.files.download(file=file_name)


@workflow.defn
class FileDownloadToPathWorkflow:
    """Workflow that downloads a file to a path on the activity worker."""

    @workflow.run
    async def run(self, file_name: str, destination: str) -> None:
        client = TemporalAsyncClient()
        await client.files.download(file=file_name, destination=destination)


@workflow.defn
class FileSearchStoreUploadWorkflow:
    """Workflow that uploads to a file search store."""

    @workflow.run
    async def run(self, store_name: str, file_path: str) -> str:
        client = TemporalAsyncClient()
        op = await client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store_name,
            file=file_path,
            config=types.UploadToFileSearchStoreConfig(
                display_name="Test Doc",
                mime_type="text/plain",
            ),
        )
        return op.name or ""


@workflow.defn
class FileSearchStoreUploadBytesWorkflow:
    """Workflow that uploads in-memory content to a file search store."""

    @workflow.run
    async def run(self, store_name: str, data: bytes) -> str:
        client = TemporalAsyncClient()
        op = await client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store_name,
            file=io.BytesIO(data),
            config=types.UploadToFileSearchStoreConfig(mime_type="text/plain"),
        )
        return op.name or ""


@workflow.defn
class RegisterFilesWorkflow:
    """Workflow that calls files.register_files."""

    @workflow.run
    async def run(self, uris: list[str]) -> str:
        # Missing credentials is a permanent error; retrying only delays it.
        client = TemporalAsyncClient(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60),
                retry_policy=RetryPolicy(maximum_attempts=1),
            )
        )
        # auth arg is ignored by TemporalAsyncFiles — the activity uses
        # credentials from GoogleGenAIPlugin init.  We pass a dummy here;
        # can't import google.auth.credentials in the sandbox so we
        # use a sentinel that satisfies the type at runtime.
        resp = await client.files.register_files(
            auth=None,  # type: ignore[arg-type]
            uris=uris,
        )
        return str(len(resp.files or []))


@workflow.defn
class ChatWorkflow:
    """Workflow that uses client.chats for multi-turn conversation."""

    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        client = TemporalAsyncClient()
        chat = client.chats.create(
            model="gemini-2.5-flash",
        )
        r1 = await chat.send_message(prompt)
        r2 = await chat.send_message("Follow up question")
        return [r1.text or "", r2.text or ""]


@workflow.defn
class InteractionCreateWorkflow:
    """Workflow that creates an interaction (non-streaming)."""

    @workflow.run
    async def run(self, prompt: str) -> dict[str, Any]:
        client = TemporalAsyncClient()
        interaction = await client.interactions.create(
            model="gemini-2.5-flash",
            input=prompt,
            timeout=120,
        )
        assert isinstance(interaction, Interaction)
        return {"id": interaction.id, "status": str(interaction.status)}


@workflow.defn
class InteractionStreamWorkflow:
    """Workflow that creates a streamed interaction and collects event types."""

    @workflow.run
    async def run(self, prompt: str) -> list[str]:
        client = TemporalAsyncClient()
        stream = await client.interactions.create(
            model="gemini-2.5-flash",
            input=prompt,
            stream=True,
        )
        assert not isinstance(stream, Interaction)
        event_types: list[str] = []
        async with stream:
            async for event in stream:
                event_types.append(event.event_type)
        return event_types


@workflow.defn
class InteractionLifecycleWorkflow:
    """Workflow that gets, cancels, and deletes an interaction."""

    @workflow.run
    async def run(self, interaction_id: str) -> dict[str, Any]:
        client = TemporalAsyncClient()
        got = await client.interactions.get(interaction_id)
        assert isinstance(got, Interaction)
        cancelled = await client.interactions.cancel(interaction_id)
        deleted = await client.interactions.delete(interaction_id)
        return {
            "got_id": got.id,
            "cancel_status": str(cancelled.status),
            "deleted": deleted,
        }


@workflow.defn
class AgentsWorkflow:
    """Workflow that exercises managed-agent CRUD."""

    @workflow.run
    async def run(self) -> dict[str, Any]:
        client = TemporalAsyncClient()
        agent = await client.agents.create(
            id="test-agent",
            system_instruction="Be helpful.",
        )
        got = await client.agents.get("test-agent")
        listing = await client.agents.list(page_size=10)
        deleted = await client.agents.delete("test-agent")
        return {
            "created_id": agent.id,
            "got_id": got.id,
            "listed_ids": [a.id for a in (listing.agents or [])],
            "next_page_token": listing.next_page_token,
            # AgentDeleteResponse defines no fields; the API's JSON comes
            # back as extras, so return the dict form.
            "delete_response": deleted.model_dump(mode="json"),
        }


@workflow.defn
class WebhooksUnsupportedWorkflow:
    """Workflow that verifies client.webhooks raises a clear error."""

    @workflow.run
    async def run(self) -> str:
        client = TemporalAsyncClient()
        try:
            _ = client.webhooks
        except RuntimeError as e:
            return str(e)
        return "no error"


# ===========================================================================
# Integration tests — run workflows against a real Temporal test server
# ===========================================================================


async def test_simple_generate_content(client: Client):
    """Basic generate_content returns text through a workflow."""
    new_client, _ = apply_plugin(client, [make_text_response("Hello from Gemini!")])

    async with new_worker(new_client, SimpleGenerateWorkflow) as worker:
        result = await new_client.execute_workflow(
            SimpleGenerateWorkflow.run,
            "Say hello",
            id=f"gemini-simple-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert result == "Hello from Gemini!"


async def test_tool_call_single_arg(client: Client):
    """Tool calling with a single-argument activity via AFC."""
    tool_tracker = ToolCallTracker()
    new_client, _ = apply_plugin(
        client,
        [
            make_function_call_response("get_weather", {"city": "Tokyo"}),
            make_text_response("The weather in Tokyo is sunny and 20C."),
        ],
    )

    async with new_worker(
        new_client,
        SingleArgToolWorkflow,
        activities=[tool_tracker.get_weather],
    ) as worker:
        result = await new_client.execute_workflow(
            SingleArgToolWorkflow.run,
            "What's the weather in Tokyo?",
            id=f"gemini-tool-single-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert tool_tracker.calls == [("get_weather", {"city": "Tokyo"})]
    assert result == "The weather in Tokyo is sunny and 20C."


async def test_tool_call_multi_arg(client: Client):
    """Tool calling with a multi-argument activity."""
    tool_tracker = ToolCallTracker()
    new_client, _ = apply_plugin(
        client,
        [
            make_function_call_response(
                "get_weather_country", {"city": "Paris", "country": "France"}
            ),
            make_text_response("Paris, France: Rainy, 15C."),
        ],
    )

    async with new_worker(
        new_client,
        MultiArgToolWorkflow,
        activities=[tool_tracker.get_weather_country],
    ) as worker:
        result = await new_client.execute_workflow(
            MultiArgToolWorkflow.run,
            "What's the weather in Paris, France?",
            id=f"gemini-tool-multi-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert tool_tracker.calls == [
        ("get_weather_country", {"city": "Paris", "country": "France"})
    ]
    assert result == "Paris, France: Rainy, 15C."


async def test_tool_failure_propagation(client: Client):
    """Tool activity failure causes the workflow to fail."""
    tool_tracker = ToolCallTracker()
    new_client, _ = apply_plugin(
        client,
        [
            make_function_call_response("get_weather_failure", {"city": "Nowhere"}),
        ],
    )

    async with new_worker(
        new_client,
        ToolFailureWorkflow,
        activities=[tool_tracker.get_weather_failure],
    ) as worker:
        with pytest.raises(WorkflowFailureError):
            await new_client.execute_workflow(
                ToolFailureWorkflow.run,
                "Weather in Nowhere?",
                id=f"gemini-tool-fail-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )

    assert tool_tracker.calls == [("get_weather_failure", {"city": "Nowhere"})]


async def test_multiple_tools_sequential(client: Client):
    """Multiple tools called in sequence within one generate_content call."""
    tool_tracker = ToolCallTracker()
    parcel_tracker = TrackParcel("acme-post")
    parcel_tagger = TagParcel()
    new_client, api_tracker = apply_plugin(
        client,
        [
            make_function_call_response("get_weather", {"city": "Tokyo"}),
            make_function_call_response(
                "get_weather_country", {"city": "Paris", "country": "France"}
            ),
            make_function_call_response("TrackParcel", {"parcel_id": "P-1"}),
            make_function_call_response("TagParcel", {"parcel_id": "P-2"}),
            make_text_response("Tokyo is sunny; Paris is rainy."),
        ],
    )

    async with new_worker(
        new_client,
        MultipleToolsWorkflow,
        activities=[
            tool_tracker.get_weather,
            tool_tracker.get_weather_country,
            parcel_tracker,
            parcel_tagger,
        ],
    ) as worker:
        result = await new_client.execute_workflow(
            MultipleToolsWorkflow.run,
            "Compare Tokyo and Paris weather",
            id=f"gemini-multi-tools-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert tool_tracker.calls == [
        ("get_weather", {"city": "Tokyo"}),
        ("get_weather_country", {"city": "Paris", "country": "France"}),
    ]
    # The class tool takes __call__'s parameters, and the registered instance
    # gets the model's value.
    assert parcel_tracker.calls == ["P-1"]
    # A quoted annotation is resolved for the call too.
    assert parcel_tagger.calls == ["P-2"]
    assert "Parcel P-2 is tagged" in json.dumps(api_tracker.requests[-1].request_dict)
    assert result == "Tokyo is sunny; Paris is rainy."


async def test_workflow_method_as_tool(client: Client):
    """A plain workflow method (not an activity) used as a tool runs in-workflow."""
    new_client, _ = apply_plugin(
        client,
        [
            make_function_call_response("lookup_city", {"city": "Berlin"}),
            make_text_response("Berlin is wonderful."),
        ],
    )

    async with new_worker(new_client, WorkflowMethodToolWorkflow) as worker:
        handle = await new_client.start_workflow(
            WorkflowMethodToolWorkflow.run,
            "Tell me about Berlin",
            id=f"gemini-wf-method-tool-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )
        result = await handle.result()
        # Query must happen while worker is alive
        tool_calls = await handle.query(WorkflowMethodToolWorkflow.get_tool_calls)

    assert tool_calls == [("lookup_city", {"city": "Berlin"})]
    assert result == "Berlin is wonderful."


async def test_streamed_generate_content(client: Client):
    """generate_content_stream collects batched chunks from the activity."""
    new_client, _ = apply_plugin(
        client, [make_text_response("The quick brown fox jumps over the lazy dog")]
    )

    async with new_worker(new_client, StreamedGenerateWorkflow) as worker:
        result = await new_client.execute_workflow(
            StreamedGenerateWorkflow.run,
            "Say something",
            id=f"gemini-streamed-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    # The tracker splits the text into per-word chunks
    assert len(result) == 9
    assert " ".join(result) == "The quick brown fox jumps over the lazy dog"


# ===========================================================================
# http_options propagation tests - per request overrides
# ===========================================================================


async def test_http_options_headers_propagate(client: Client):
    """Custom headers passed via http_options arrive at the activity."""
    new_client, api_tracker = apply_plugin(client, [make_text_response("ok")])

    async with new_worker(new_client, HttpOptionsWorkflow) as worker:
        await new_client.execute_workflow(
            HttpOptionsWorkflow.run,
            args=["hi", {"headers": {"X-Custom": "test-value"}}],
            id=f"gemini-http-headers-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.requests) == 1
    opts = api_tracker.requests[0].http_options_overrides
    assert opts is not None
    assert opts.headers == {"X-Custom": "test-value"}


async def test_http_options_api_version_propagates(client: Client):
    """api_version passed via http_options arrives at the activity."""
    new_client, api_tracker = apply_plugin(client, [make_text_response("ok")])

    async with new_worker(new_client, HttpOptionsWorkflow) as worker:
        await new_client.execute_workflow(
            HttpOptionsWorkflow.run,
            args=["hi", {"api_version": "v1"}],
            id=f"gemini-http-version-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.requests) == 1
    opts = api_tracker.requests[0].http_options_overrides
    assert opts is not None
    assert opts.api_version == "v1"


async def test_http_options_base_url_propagates(client: Client):
    """base_url passed via http_options arrives at the activity."""
    new_client, api_tracker = apply_plugin(client, [make_text_response("ok")])

    async with new_worker(new_client, HttpOptionsWorkflow) as worker:
        await new_client.execute_workflow(
            HttpOptionsWorkflow.run,
            args=["hi", {"base_url": "https://custom.example.com"}],
            id=f"gemini-http-base-url-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.requests) == 1
    opts = api_tracker.requests[0].http_options_overrides
    assert opts is not None
    assert opts.base_url == "https://custom.example.com"


async def test_http_options_multiple_fields_propagate(client: Client):
    """Multiple http_options fields propagate together to the activity."""
    new_client, api_tracker = apply_plugin(client, [make_text_response("ok")])

    async with new_worker(new_client, HttpOptionsWorkflow) as worker:
        await new_client.execute_workflow(
            HttpOptionsWorkflow.run,
            args=[
                "hi",
                {
                    "api_version": "v1beta",
                    "headers": {"X-Foo": "bar"},
                    "base_url": "https://other.example.com",
                },
            ],
            id=f"gemini-http-multi-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.requests) == 1
    opts = api_tracker.requests[0].http_options_overrides
    assert opts is not None
    assert opts.api_version == "v1beta"
    assert opts.headers == {"X-Foo": "bar"}
    assert opts.base_url == "https://other.example.com"


async def test_no_http_options_passes_none(client: Client):
    """When no per-request http_options are set, None reaches the activity."""
    new_client, api_tracker = apply_plugin(client, [make_text_response("ok")])

    async with new_worker(new_client, SimpleGenerateWorkflow) as worker:
        await new_client.execute_workflow(
            SimpleGenerateWorkflow.run,
            "hi",
            id=f"gemini-http-none-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.requests) == 1
    assert api_tracker.requests[0].http_options_overrides is None


# ===========================================================================
# File upload/download tests
# ===========================================================================


async def test_file_upload_str_path(client: Client):
    """Upload a file via str path dispatches through the activity."""
    new_client, api_tracker = apply_plugin(client, [])

    async with new_worker(new_client, FileUploadStrWorkflow) as worker:
        result = await new_client.execute_workflow(
            FileUploadStrWorkflow.run,
            "/tmp/test.txt",
            id=f"gemini-file-upload-str-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.file_upload_requests) == 1
    req = api_tracker.file_upload_requests[0]
    assert req.file_path == "/tmp/test.txt"
    assert req.file_base64 is None
    assert req.file_bytes is None
    assert req.config is not None
    assert req.config.display_name == "Test File"
    assert result == "files/test-uploaded-file"


async def test_file_upload_bytes(client: Client):
    """Upload a file via io.BytesIO sends bytes through the activity."""
    new_client, api_tracker = apply_plugin(client, [])

    async with new_worker(new_client, FileUploadBytesWorkflow) as worker:
        result = await new_client.execute_workflow(
            FileUploadBytesWorkflow.run,
            b"hello world",
            id=f"gemini-file-upload-bytes-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.file_upload_requests) == 1
    req = api_tracker.file_upload_requests[0]
    assert req.file_base64 is not None
    assert base64.b64decode(req.file_base64) == b"hello world"
    assert req.file_bytes is None
    assert req.file_path is None
    assert req.config is not None
    assert req.config.display_name == "Bytes File"
    assert result == "files/test-uploaded-file"


async def test_file_download(client: Client):
    """Download a file dispatches through the activity and returns bytes."""
    new_client, api_tracker = apply_plugin(client, [])

    async with new_worker(new_client, FileDownloadWorkflow) as worker:
        result = await new_client.execute_workflow(
            FileDownloadWorkflow.run,
            "files/some-file",
            id=f"gemini-file-download-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.file_download_requests) == 1
    assert api_tracker.file_download_requests[0].file == "files/some-file"
    assert result == b"fake file content"


async def test_file_download_to_path(client: Client):
    """Download destinations are passed to the activity worker."""
    new_client, api_tracker = apply_plugin(client, [])

    async with new_worker(new_client, FileDownloadToPathWorkflow) as worker:
        await new_client.execute_workflow(
            FileDownloadToPathWorkflow.run,
            args=["files/some-file", "/tmp/downloaded-file"],
            id=f"gemini-file-download-to-path-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.file_download_requests) == 1
    request = api_tracker.file_download_requests[0]
    assert request.file == "files/some-file"
    assert request.destination == "/tmp/downloaded-file"


# ===========================================================================
# File search store upload tests
# ===========================================================================


async def test_file_search_store_upload(client: Client):
    """Upload to file search store dispatches through the activity."""
    new_client, api_tracker = apply_plugin(client, [])

    async with new_worker(new_client, FileSearchStoreUploadWorkflow) as worker:
        result = await new_client.execute_workflow(
            FileSearchStoreUploadWorkflow.run,
            args=["fileSearchStores/my-store", "/tmp/doc.txt"],
            id=f"gemini-fss-upload-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.file_search_store_upload_requests) == 1
    req = api_tracker.file_search_store_upload_requests[0]
    assert req.file_search_store_name == "fileSearchStores/my-store"
    assert req.file_path == "/tmp/doc.txt"
    assert req.config is not None
    assert req.config.display_name == "Test Doc"
    assert result == "operations/test-op"


async def test_file_search_store_upload_bytes(client: Client):
    """Upload in-memory content to a file search store sends it through the activity."""
    new_client, api_tracker = apply_plugin(client, [])

    async with new_worker(new_client, FileSearchStoreUploadBytesWorkflow) as worker:
        result = await new_client.execute_workflow(
            FileSearchStoreUploadBytesWorkflow.run,
            args=["fileSearchStores/my-store", b"hello world"],
            id=f"gemini-fss-upload-bytes-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.file_search_store_upload_requests) == 1
    req = api_tracker.file_search_store_upload_requests[0]
    assert req.file_search_store_name == "fileSearchStores/my-store"
    assert req.file_base64 is not None
    assert base64.b64decode(req.file_base64) == b"hello world"
    assert req.file_bytes is None
    assert req.file_path is None
    assert result == "operations/test-op"


# ===========================================================================
# Multi-turn chat tests
# ===========================================================================


async def test_chat_multi_turn(client: Client):
    """Multi-turn chat sends multiple requests through the activity."""
    new_client, api_tracker = apply_plugin(
        client,
        [
            make_text_response("First answer"),
            make_text_response("Second answer"),
        ],
    )

    async with new_worker(new_client, ChatWorkflow) as worker:
        result = await new_client.execute_workflow(
            ChatWorkflow.run,
            "Hello",
            id=f"gemini-chat-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert len(api_tracker.requests) == 2
    assert result == ["First answer", "Second answer"]


class _FakeAsyncStream:
    """Minimal stand-in for the SDK's AsyncStream in mocked-client tests."""

    def __init__(self, events: list[Any]) -> None:
        self._events = events

    def __aiter__(self) -> Any:
        return self._gen()

    async def _gen(self) -> Any:
        for event in self._events:
            yield event

    async def __aenter__(self) -> "_FakeAsyncStream":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        pass


# ===========================================================================
# Full integration test — real activities, mocked client
# ===========================================================================


def _apply_plugin_with_mock_client(
    client: Client, mock_responses: list[str], call_seconds: float = 0
) -> Client:
    """Create a real GoogleGenAIPlugin with real activities but a mocked client.

    Unlike ``apply_plugin``, this does NOT replace the activities.  The
    real ``GeminiApiCaller.activities()`` are registered, exercising the
    full activity code path.
    """
    plugin = GoogleGenAIPlugin(_mock_gemini_client(mock_responses, call_seconds))
    config = client.config()
    config["plugins"] = [plugin]
    return Client(**config)


def _mock_gemini_client(
    mock_responses: list[str], call_seconds: float = 0
) -> GeminiClient:
    """Build a ``genai.Client`` whose HTTP layer and file methods are mocked.

    No network calls are made. Each API call takes ``call_seconds``.
    """
    gemini = GeminiClient(api_key="fake-test-key")

    call_state = {"index": 0}

    async def fake_async_request(*_args: Any, **_kwargs: Any) -> SdkHttpResponse:
        idx = call_state["index"]
        call_state["index"] += 1
        if idx >= len(mock_responses):
            raise RuntimeError(
                f"No more mock responses (called {idx + 1} times, "
                f"have {len(mock_responses)})"
            )
        await asyncio.sleep(call_seconds)
        return SdkHttpResponse(
            headers={"content-type": "application/json"},
            body=mock_responses[idx],
        )

    async def fake_async_request_streamed(*_args: Any, **_kwargs: Any) -> Any:
        idx = call_state["index"]
        call_state["index"] += 1
        if idx >= len(mock_responses):
            raise RuntimeError(
                f"No more mock responses (called {idx + 1} times, "
                f"have {len(mock_responses)})"
            )

        async def _gen():
            await asyncio.sleep(call_seconds)
            yield SdkHttpResponse(
                headers={"content-type": "application/json"},
                body=mock_responses[idx],
            )

        return _gen()

    gemini._api_client.async_request = fake_async_request  # type: ignore[assignment]
    gemini._api_client.async_request_streamed = fake_async_request_streamed  # type: ignore[assignment]

    # Mock file operations at the high-level SDK interface (these are what
    # the real activities call).
    async def delayed_response(value: Any, *_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(call_seconds)
        return value

    gemini.aio.files.upload = AsyncMock(  # type: ignore[method-assign]
        side_effect=functools.partial(
            delayed_response,
            types.File(
                name="files/mock-uploaded",
                uri="https://fake.uri/files/mock-uploaded",
                size_bytes=42,
            ),
        )
    )
    gemini.aio.files.download = AsyncMock(  # type: ignore[method-assign]
        side_effect=functools.partial(delayed_response, b"mock download content")
    )
    gemini.aio.file_search_stores.upload_to_file_search_store = AsyncMock(  # type: ignore[method-assign]
        side_effect=functools.partial(
            delayed_response,
            types.UploadToFileSearchStoreOperation.model_validate(
                {"name": "operations/mock-op"}
            ),
        )
    )

    # Interactions and agents go through the vendored nextgen client (not
    # BaseApiClient); inject a mock instance so the real activities exercise
    # their code path without network access.
    interaction = _deserialize(make_interaction_dict(), Interaction)
    sse_events = [
        _deserialize(e, InteractionSSEEvent) for e in make_interaction_sse_events()
    ]

    async def _interactions_create(*_args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(call_seconds)
        if kwargs.get("stream"):
            return _FakeAsyncStream(sse_events)
        return interaction

    mock_interactions = MagicMock()
    mock_interactions.create = _interactions_create
    mock_agents = MagicMock()
    mock_agents.create = AsyncMock(
        side_effect=functools.partial(
            delayed_response, _deserialize(make_agent_dict(), Agent)
        )
    )
    # The interactions/agents resources are cached lazily on the async client;
    # set them so the activities' client.aio.interactions/.agents calls hit the
    # mocks instead of the network.
    gemini.aio._interactions = mock_interactions  # type: ignore[assignment]
    gemini.aio._agents = mock_agents  # type: ignore[assignment]
    return gemini


@pytest.mark.parametrize(
    ("activity_config", "call_seconds", "heartbeat_timeout"),
    [
        ("none", 0, timedelta(seconds=10)),
        ("no-heartbeat-timeout", 0, timedelta(seconds=10)),
        ("heartbeat-off", 0, None),
        ("heartbeat-1s", 1.5, timedelta(seconds=1)),
    ],
    ids=["none", "no-heartbeat-timeout", "heartbeat-off", "heartbeat-1s"],
)
async def test_full_integration_with_mock_client(
    client: Client,
    activity_config: str,
    call_seconds: float,
    heartbeat_timeout: timedelta | None,
):
    """Run a workflow through real activities with a mocked genai.Client.

    This is the only test that exercises the actual activity implementations
    in _gemini_activity.py.  Every other test uses the GeminiApiCallTracker
    which replaces the activities entirely.

    Every activity gets a 10-second heartbeat timeout unless the
    activity_config sets one, even to None. "heartbeat-1s" passes only if the
    activities heartbeat: its API calls take 1.5 seconds and it doesn't retry.
    """
    # Mock responses are consumed in order by the async_request and
    # async_request_streamed mocks.  Steps 3-5 (file upload, download,
    # store upload) are mocked separately at the SDK level and don't
    # consume from this list.
    new_client = _apply_plugin_with_mock_client(
        client,
        [
            make_text_response("Real activity response"),  # generate_content
            make_text_response("Streamed via real activity"),  # generate_content_stream
            make_text_response("Grounded RAG answer"),  # RAG query with file_search
            make_text_response(""),  # file_search_stores.delete
        ],
        call_seconds,
    )

    async with new_worker(new_client, FullIntegrationWorkflow) as worker:
        handle = await new_client.start_workflow(
            FullIntegrationWorkflow.run,
            args=["test prompt", activity_config],
            id=f"gemini-full-integration-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )
        result = await handle.result()

    heartbeat_timeouts = [
        e.activity_task_scheduled_event_attributes.heartbeat_timeout.ToTimedelta()
        or None
        async for e in handle.fetch_history_events()
        if e.HasField("activity_task_scheduled_event_attributes")
    ]
    assert heartbeat_timeouts == [heartbeat_timeout] * 10
    assert result["generate"] == "Real activity response"
    assert len(result["stream_chunks"]) > 0
    assert "Streamed" in " ".join(result["stream_chunks"])
    assert result["upload_name"] == "files/mock-uploaded"
    assert result["download"] == "mock download content"
    assert result["fss_upload_op"] == "operations/mock-op"
    assert result["rag"] == "Grounded RAG answer"
    assert result["store_deleted"] is True
    assert result["interaction_id"] == INTERACTION_ID
    assert result["interaction_events"] == [
        "interaction.created",
        "step.delta",
        "step.delta",
        "interaction.completed",
    ]
    assert result["agent_id"] == "test-agent"


@pytest.mark.parametrize("call", ["model", "interaction-stream"])
async def test_workflow_cancellation_stops_gemini_call(client: Client, call: str):
    """A timer heartbeat carries cancellation to a running SDK call."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def wait_for_cancel(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    gemini = _mock_gemini_client(
        [make_text_response("")] * 4,
    )
    if call == "model":
        gemini._api_client.async_request = wait_for_cancel  # type: ignore[assignment]
    else:
        stream = _FakeAsyncStream([])

        async def blocked_stream() -> Any:
            await wait_for_cancel()
            yield None

        stream._gen = blocked_stream  # type: ignore[method-assign]
        create = gemini.aio.interactions.create

        async def create_interaction(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("stream"):
                return stream
            return await create(*args, **kwargs)

        gemini.aio.interactions.create = create_interaction  # type: ignore[method-assign]

    config = client.config()
    config["plugins"] = [GoogleGenAIPlugin(gemini)]
    new_client = Client(**config)
    async with new_worker(new_client, FullIntegrationWorkflow) as worker:
        handle = await new_client.start_workflow(
            FullIntegrationWorkflow.run,
            args=["test prompt", "heartbeat-1s"],
            id=f"gemini-cancel-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        await handle.cancel()
        await asyncio.wait_for(cancelled.wait(), timeout=5)
        with pytest.raises(WorkflowFailureError) as exc_info:
            await handle.result()
        assert isinstance(exc_info.value.cause, CancelledError)


async def test_register_files_without_credentials_fails(client: Client):
    """register_files raises when no credentials are available."""
    # _apply_plugin_with_mock_client uses api_key auth with no
    # extra_credentials, so the activity should raise ValueError.
    new_client = _apply_plugin_with_mock_client(client, [])

    async with new_worker(new_client, RegisterFilesWorkflow) as worker:
        with pytest.raises(WorkflowFailureError) as exc_info:
            await new_client.execute_workflow(
                RegisterFilesWorkflow.run,
                ["gs://bucket/file.txt"],
                id=f"gemini-register-no-creds-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )

    # The error is nested: WorkflowFailureError → ActivityError → ApplicationError
    cause = exc_info.value.cause
    while cause.__cause__ is not None:
        cause = cause.__cause__
    assert "No credentials available for register_files" in str(cause)


# ===========================================================================
# TemporalAsyncClient wiring tests
# ===========================================================================


def test_temporal_async_client_has_temporal_files():
    """TemporalAsyncClient() returns a client with TemporalAsyncFiles."""
    client = TemporalAsyncClient()
    assert isinstance(client, TemporalAsyncClient)
    assert isinstance(client.files, TemporalAsyncFiles)


def test_temporal_async_client_has_temporal_file_search_stores():
    """TemporalAsyncClient() returns a client with TemporalAsyncFileSearchStores."""
    client = TemporalAsyncClient()
    assert isinstance(client.file_search_stores, TemporalAsyncFileSearchStores)


# ===========================================================================
# Unit tests for _TemporalApiClient
# ===========================================================================


def test_sync_request_raises():
    """Synchronous request() raises RuntimeError."""
    api_client = _TemporalApiClient()
    with pytest.raises(RuntimeError, match="Synchronous requests are not supported"):
        api_client.request("GET", "/test", {})


def test_sync_request_streamed_raises():
    """Synchronous request_streamed() raises RuntimeError."""
    api_client = _TemporalApiClient()
    with pytest.raises(RuntimeError, match="Synchronous streaming is not supported"):
        api_client.request_streamed("GET", "/test", {})


def test_upload_file_raises():
    """Low-level upload_file() raises NotImplementedError."""
    api_client = _TemporalApiClient()
    with pytest.raises(NotImplementedError, match="client.files.upload"):
        api_client.upload_file()


def test_download_file_raises():
    """Low-level download_file() raises NotImplementedError."""
    api_client = _TemporalApiClient()
    with pytest.raises(NotImplementedError, match="client.files.download"):
        api_client.download_file()


# ===========================================================================
# Unit tests for activity_as_tool
# ===========================================================================


def test_activity_as_tool_bare_function_raises():
    """activity_as_tool rejects a function without @activity.defn."""

    async def not_an_activity(x: str) -> str:
        return x

    with pytest.raises(GoogleGenAIError, match="@activity.defn"):
        activity_as_tool(not_an_activity)


def test_activity_as_tool_preserves_name():
    """Returned wrapper keeps the original function name."""
    wrapper = activity_as_tool(ToolCallTracker.get_weather)
    assert wrapper.__name__ == "get_weather"


@activity.defn
class LocateParcel:
    """Locate a parcel."""

    async def __call__(self, parcel_id: str, /) -> str:
        return parcel_id


@dataclass
class DataclassParcel(TrackParcel):
    carrier: str = "acme-post"


class ShopParcel(TrackParcel):
    """Track parcels for one shop."""


@activity.defn
class ParcelRef(NamedTuple):
    parcel_id: str

    async def __call__(self) -> str:
        return self.parcel_id


@activity.defn
class StaticParcel:
    @staticmethod
    async def __call__(parcel_id: str) -> str:
        return parcel_id


@activity.defn
class ClassParcel:
    @classmethod
    async def __call__(cls, parcel_id: str) -> str:
        return parcel_id


def test_activity_as_tool_preserves_doc():
    """Returned wrapper keeps the original docstring."""
    wrapper = activity_as_tool(ToolCallTracker.get_weather)
    assert wrapper.__doc__ == "Get the weather for a given city."
    # A callable class's tool takes __call__'s own docstring, else the class's,
    # unless dataclasses or namedtuple wrote it, else that of a __call__ it
    # inherits.
    assert activity_as_tool(TrackParcel).__doc__ == "Track a parcel."
    assert activity_as_tool(LocateParcel).__doc__ == "Locate a parcel."
    assert activity_as_tool(ShopParcel).__doc__ == "Track parcels for one shop."
    assert activity_as_tool(DataclassParcel).__doc__ == "Track a parcel."
    assert activity_as_tool(ParcelRef).__doc__ is None


def test_activity_as_tool_preserves_signature():
    """Returned wrapper has the correct parameter signature (self hidden)."""
    wrapper = activity_as_tool(ToolCallTracker.get_weather)
    sig = inspect.signature(wrapper)
    params = list(sig.parameters.keys())
    assert params == ["city"]
    # Gemini passes arguments by name, so a positional-only parameter of a
    # callable class's __call__ binds by name.
    sig = inspect.signature(activity_as_tool(LocateParcel))
    assert sig.bind(parcel_id="P-1").args == ("P-1",)
    # A staticmethod __call__ keeps every parameter; a classmethod drops cls.
    for cls in (StaticParcel, ClassParcel):
        assert list(inspect.signature(activity_as_tool(cls)).parameters) == [
            "parcel_id"
        ]
    # Gemini converts the model's arguments with the signature's types, so
    # they are resolved.
    sig = inspect.signature(activity_as_tool(TagParcel))
    assert sig.parameters["parcel_id"].annotation is str
    assert sig.return_annotation is str


def test_activity_as_tool_multi_arg_signature():
    """Multi-arg activity preserves all parameter names (self hidden)."""
    wrapper = activity_as_tool(ToolCallTracker.get_weather_country)
    sig = inspect.signature(wrapper)
    params = list(sig.parameters.keys())
    assert params == ["city", "country"]


def test_activity_as_tool_is_async_callable():
    """Returned wrapper is an async callable."""
    wrapper = activity_as_tool(ToolCallTracker.get_weather)
    assert inspect.iscoroutinefunction(wrapper)


@activity.defn
class NoCallActivity:
    pass


class UnresolvedCallActivity(TrackParcel):
    # Not decorated: @activity.defn would fail on the annotation itself.
    async def __call__(self, parcel_id: "MissingType") -> str:  # type: ignore[name-defined] # pyright: ignore[reportUndefinedVariable] # noqa: F821
        return str(parcel_id)


@activity.defn
class KeywordOnlyCallActivity:
    async def __call__(self, *, parcel_id: str) -> str:
        return parcel_id


@activity.defn
class VarArgsCallActivity:
    async def __call__(self, parcel_id: str, *tags: str) -> str:
        return parcel_id


@activity.defn
class KwargsCallActivity:
    async def __call__(self, parcel_id: str, **extra: str) -> str:
        return parcel_id


@activity.defn
class KeywordPartialCallActivity:
    async def _track(self, parcel_id: str, carrier: str = "acme-post") -> str:
        return f"{parcel_id}:{carrier}"

    __call__ = functools.partialmethod(_track, carrier="fast-freight")


@pytest.mark.parametrize(
    "activity_def, message",
    [
        (NoCallActivity, "needs a __call__"),
        (UnresolvedCallActivity, "name 'MissingType' is not defined"),
        (
            KeywordOnlyCallActivity,
            r"cannot take \*args, keyword-only .* \('parcel_id'\)",
        ),
        (VarArgsCallActivity, r"cannot take \*args, keyword-only .* \('tags'\)"),
        (KwargsCallActivity, r"cannot take \*args, keyword-only .* \('extra'\)"),
        (KeywordPartialCallActivity, "partialmethod binds an argument by keyword"),
        (TrackParcel("acme-post"), "Pass the activity class TrackParcel"),
    ],
)
def test_activity_as_tool_rejects_unreadable_call(
    activity_def: Any, message: str
) -> None:
    """A class whose __call__ the tool can't use, or an instance, fails when built."""
    with pytest.raises(ValueError, match=message):
        activity_as_tool(activity_def)


# ===========================================================================
# Bound-method tool wrapping - shields workflow-method tools from google-genai's
# internal config deep-copy (>= 2.8.0), which would otherwise clone the workflow
# instance and drop in-workflow state mutations.  Version-independent unit tests.
# ===========================================================================


class _StatefulTool:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def lookup_city(self, city: str) -> str:
        """Look up info about a city."""
        self.calls.append(city)
        return f"{city} is great"


@activity.defn
async def quoted_parcel_status(parcel_id: "str", note: "list[str]") -> "str":
    """Report a parcel's status."""
    return f"{parcel_id}: {', '.join(note)}"


def test_activity_as_tool_resolves_quoted_annotations():
    """A quoted annotation on a function activity is resolved in its own module."""
    from google.genai._extra_utils import convert_argument_from_function

    tool = activity_as_tool(
        quoted_parcel_status,
        activity_config=ActivityConfig(start_to_close_timeout=timedelta(seconds=5)),
    )
    args = convert_argument_from_function(
        {"parcel_id": "P-1", "note": ["a", "b"]}, tool
    )
    assert args == {"parcel_id": "P-1", "note": ["a", "b"]}


async def test_closure_if_bound_method_unbinds_and_mutates_original():
    """A bound method becomes a plain function that still mutates the real instance."""
    obj = _StatefulTool()
    wrapped = cast(Callable[..., Any], _closure_if_bound_method(obj.lookup_city))

    # No longer a bound method (so deepcopy leaves it — and its captured self —
    # intact), but name/doc/signature are preserved for AFC schema building.
    assert not inspect.ismethod(wrapped)
    assert wrapped.__name__ == "lookup_city"
    assert wrapped.__doc__ == "Look up info about a city."
    assert list(inspect.signature(wrapped).parameters) == ["city"]

    assert await wrapped("Berlin") == "Berlin is great"
    assert obj.calls == ["Berlin"]


def test_closure_survives_deepcopy_bound_method_does_not():
    """The wrapper keeps its instance across a deep-copy; a raw bound method clones it."""
    import copy

    obj = _StatefulTool()

    # Raw bound method: deepcopy clones __self__ (the 2.8.0 failure mode).
    copied_method = copy.deepcopy(obj.lookup_city)
    assert inspect.ismethod(copied_method)
    assert copied_method.__self__ is not obj

    # Closure: deepcopy is a no-op, so the captured instance is preserved.
    wrapped = _closure_if_bound_method(obj.lookup_city)
    assert copy.deepcopy(wrapped) is wrapped


def test_closure_if_bound_method_passes_through_non_methods():
    """Plain functions and activity_as_tool wrappers are left untouched."""

    def plain(city: str) -> str:
        return city

    assert _closure_if_bound_method(plain) is plain
    activity_tool = activity_as_tool(ToolCallTracker.get_weather)
    assert _closure_if_bound_method(activity_tool) is activity_tool


def test_wrap_bound_method_tools_config_forms():
    """Config tools are wrapped for both model and dict configs, without mutating the caller."""
    obj = _StatefulTool()

    # Model config: bound method wrapped, caller's config left as-is.
    config = types.GenerateContentConfig(tools=[obj.lookup_city])
    wrapped = _wrap_bound_method_tools(config)
    assert isinstance(wrapped, types.GenerateContentConfig)
    assert wrapped is not config
    assert config.tools == [obj.lookup_city]  # original untouched
    assert wrapped.tools is not None
    assert not inspect.ismethod(wrapped.tools[0])

    # Dict config: same, and the original dict/list are not mutated.
    dict_config: types.GenerateContentConfigDict = {"tools": [obj.lookup_city]}
    wrapped_dict = _wrap_bound_method_tools(dict_config)
    assert isinstance(wrapped_dict, dict)
    assert dict_config.get("tools") == [obj.lookup_city]
    wrapped_tools = wrapped_dict.get("tools")
    assert wrapped_tools is not None
    assert not inspect.ismethod(wrapped_tools[0])

    # No bound methods -> returned unchanged (no needless copy).
    def plain(city: str) -> str:
        return city

    plain_config = types.GenerateContentConfig(tools=[plain])
    assert _wrap_bound_method_tools(plain_config) is plain_config
    assert _wrap_bound_method_tools(None) is None


# ===========================================================================
# Unit tests for TemporalAsyncClient
# ===========================================================================


def test_temporal_async_client_vertexai_config():
    """TemporalAsyncClient() forwards Vertex AI configuration to the _TemporalApiClient."""
    result = TemporalAsyncClient(vertexai=True, project="proj", location="us-central1")
    assert result._api_client.vertexai is True
    assert result._api_client.project == "proj"
    assert result._api_client.location == "us-central1"


# ===========================================================================
# Unit tests for io.IOBase text-stream rejection
# ===========================================================================


async def test_file_upload_text_stream_raises():
    """TemporalAsyncFiles.upload rejects text streams with a clear TypeError."""
    files = TemporalAsyncFiles(_TemporalApiClient())
    with pytest.raises(
        TypeError, match="file must be a binary stream when passing an io.IOBase"
    ):
        await files.upload(file=io.StringIO("text"))


async def test_file_search_store_upload_text_stream_raises():
    """TemporalAsyncFileSearchStores.upload_to_file_search_store rejects text streams."""
    stores = TemporalAsyncFileSearchStores(_TemporalApiClient())
    with pytest.raises(
        TypeError, match="file must be a binary stream when passing an io.IOBase"
    ):
        await stores.upload_to_file_search_store(
            file_search_store_name="fileSearchStores/x",
            file=io.StringIO("text"),
        )


# ===========================================================================
# Interactions API tests
# ===========================================================================


async def test_interaction_create(client: Client):
    """Non-streaming interactions.create returns a typed Interaction."""
    new_client, tracker = apply_plugin(client, [])

    async with new_worker(new_client, InteractionCreateWorkflow) as worker:
        result = await new_client.execute_workflow(
            InteractionCreateWorkflow.run,
            "What's an interaction?",
            id=f"gemini-interaction-create-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert result == {"id": INTERACTION_ID, "status": "completed"}
    assert len(tracker.interaction_requests) == 1
    params = tracker.interaction_requests[0].params
    assert params["model"] == "gemini-2.5-flash"
    assert params["input"] == "What's an interaction?"
    # stream selects the activity; timeout maps to start_to_close_timeout.
    assert "stream" not in params
    assert "timeout" not in params


async def test_interaction_create_stream(client: Client):
    """Streamed interactions.create yields typed events in order."""
    new_client, tracker = apply_plugin(client, [])

    async with new_worker(new_client, InteractionStreamWorkflow) as worker:
        result = await new_client.execute_workflow(
            InteractionStreamWorkflow.run,
            "Stream me",
            id=f"gemini-interaction-stream-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert result == [
        "interaction.created",
        "step.delta",
        "step.delta",
        "interaction.completed",
    ]
    assert len(tracker.interaction_requests) == 1
    assert "stream" not in tracker.interaction_requests[0].params


async def test_interaction_lifecycle(client: Client):
    """interactions.get/cancel/delete forward the interaction id."""
    new_client, tracker = apply_plugin(client, [])

    async with new_worker(new_client, InteractionLifecycleWorkflow) as worker:
        result = await new_client.execute_workflow(
            InteractionLifecycleWorkflow.run,
            "interactions/abc",
            id=f"gemini-interaction-lifecycle-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert result["got_id"] == INTERACTION_ID
    assert result["cancel_status"] == "cancelled"
    assert result["deleted"] == {"deleted": True}
    assert [r.id for r in tracker.interaction_id_requests] == ["interactions/abc"] * 3


async def test_agents_crud(client: Client):
    """agents.create/get/list/delete round-trip through activities."""
    new_client, tracker = apply_plugin(client, [])

    async with new_worker(new_client, AgentsWorkflow) as worker:
        result = await new_client.execute_workflow(
            AgentsWorkflow.run,
            id=f"gemini-agents-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert result["created_id"] == "test-agent"
    assert result["got_id"] == "test-agent"
    assert result["listed_ids"] == ["test-agent"]
    assert result["next_page_token"] == "next-tok"
    assert result["delete_response"]["id"] == "test-agent"
    # create + list went through the no-id request path
    assert [r.params.get("page_size") for r in tracker.interaction_requests] == [
        None,
        10,
    ]


async def test_webhooks_unsupported(client: Client):
    """client.webhooks raises a clear error inside a workflow."""
    new_client, _ = apply_plugin(client, [])

    async with new_worker(new_client, WebhooksUnsupportedWorkflow) as worker:
        result = await new_client.execute_workflow(
            WebhooksUnsupportedWorkflow.run,
            id=f"gemini-webhooks-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )

    assert "client.webhooks is not supported in Temporal workflows" in result


# ===========================================================================
# Unit tests for interactions helpers
# ===========================================================================


def test_pop_timeout_maps_to_activity_config():
    """A numeric timeout kwarg becomes the activity start_to_close_timeout."""
    from temporalio.google_genai._temporal_interactions import _pop_timeout

    config = ActivityConfig()
    params: dict[str, Any] = {"model": "gemini-2.5-flash", "timeout": 120}
    _pop_timeout(params, config)
    assert "timeout" not in params
    assert config.get("start_to_close_timeout") == timedelta(seconds=120)


def test_pop_timeout_rejects_non_numeric():
    """Non-numeric timeouts (e.g. httpx.Timeout) are rejected."""
    import httpx

    from temporalio.google_genai._temporal_interactions import _pop_timeout

    with pytest.raises(ValueError, match="timeout must be numeric seconds"):
        _pop_timeout({"timeout": httpx.Timeout(5.0)}, ActivityConfig())


# ===========================================================================
# Retry handling + error classification (Temporal owns retries)
# ===========================================================================


def test_plugin_rejects_client_retry_options():
    """A genai.Client with retry_options is rejected at plugin construction."""
    from google.genai.types import HttpOptions, HttpRetryOptions

    from temporalio.google_genai._google_genai_plugin import (
        _reject_sdk_retries,
    )

    client = GeminiClient(
        api_key="fake-test-key",
        http_options=HttpOptions(retry_options=HttpRetryOptions(attempts=3)),
    )
    with pytest.raises(ValueError, match="retry_options"):
        _reject_sdk_retries(client)


def test_plugin_allows_no_retry_options():
    """A default client (no retry_options) passes the retry check."""
    from temporalio.google_genai._google_genai_plugin import (
        _reject_sdk_retries,
    )

    _reject_sdk_retries(GeminiClient(api_key="fake-test-key"))


def test_process_http_options_rejects_retry_options():
    """Per-request http_options.retry_options raises in the workflow."""
    from google.genai.types import HttpOptions, HttpRetryOptions

    from temporalio.google_genai._temporal_api_client import _TemporalApiClient

    with pytest.raises(GoogleGenAIError, match="retry_options"):
        _TemporalApiClient._process_http_options(
            HttpOptions(retry_options=HttpRetryOptions(attempts=2)),
            ActivityConfig(),
        )


@pytest.mark.parametrize(
    "operation", ["upload", "download", "register_files", "upload_to_file_search_store"]
)
async def test_file_calls_reject_retry_options_before_scheduling(
    operation: str, monkeypatch: pytest.MonkeyPatch
):
    """File calls leave retries to Temporal, just like model requests."""
    client = TemporalAsyncClient()
    execute = AsyncMock(return_value=b"content")
    monkeypatch.setattr(workflow, "execute_activity", execute)
    options = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=2))

    with pytest.raises(GoogleGenAIError, match="retry_options"):
        if operation == "upload":
            await client.files.upload(
                file=io.BytesIO(b"data"),
                config=types.UploadFileConfig(http_options=options),
            )
        elif operation == "download":
            await client.files.download(
                file="files/example",
                config={"http_options": {"retry_options": {"attempts": 2}}},
            )
        elif operation == "register_files":
            await client.files.register_files(
                auth=MagicMock(),
                uris=["gs://bucket/example"],
                config=types.RegisterFilesConfig(http_options=options),
            )
        else:
            await client.file_search_stores.upload_to_file_search_store(
                file_search_store_name="fileSearchStores/example",
                file=io.BytesIO(b"data"),
                config=types.UploadToFileSearchStoreConfig(http_options=options),
            )
    execute.assert_not_awaited()


async def test_file_retry_options_replay_before_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    """An older history already contains the download Activity."""
    monkeypatch.setattr(workflow, "in_workflow", lambda: True)
    monkeypatch.setattr(workflow, "patched", lambda _: False)
    execute = AsyncMock(return_value=b"content")
    monkeypatch.setattr(workflow, "execute_activity", execute)

    result = await TemporalAsyncClient().files.download(
        file="files/example",
        config={"http_options": {"retry_options": {"attempts": 2}}},
    )

    assert result == b"content"
    execute.assert_awaited_once()


def test_classify_api_error_retryable_vs_non_retryable():
    """Transient HTTP statuses stay retryable; client errors are non-retryable."""
    from google.genai import errors

    from temporalio.google_genai._gemini_activity import _classify_api_error

    client_err = errors.ClientError.__new__(errors.ClientError)
    client_err.code = 400
    classified = _classify_api_error(client_err)
    assert classified.non_retryable is True
    assert classified.type == "ClientError"

    server_err = errors.ServerError.__new__(errors.ServerError)
    server_err.code = 503
    assert _classify_api_error(server_err).non_retryable is False


class _StatusCodeError(Exception):
    """Stand-in for the vendored client's ``APIStatusError`` family."""

    def __init__(self, status_code: int | None) -> None:
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422])
def test_classify_status_error_client_errors_are_non_retryable(status: int):
    """Permanent client errors from the vendored client fail the workflow fast."""
    from temporalio.google_genai._gemini_activity import _classify_status_error

    classified = _classify_status_error(_StatusCodeError(status))
    assert classified is not None
    assert classified.non_retryable is True
    assert classified.type == "_StatusCodeError"


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_classify_status_error_transient_statuses_stay_retryable(status: int):
    """Transient statuses from the vendored client keep the retry policy."""
    from temporalio.google_genai._gemini_activity import _classify_status_error

    classified = _classify_status_error(_StatusCodeError(status))
    assert classified is not None
    assert classified.non_retryable is False


@pytest.mark.parametrize("error", [_StatusCodeError(None), _StatusCodeError(200)])
def test_classify_status_error_ignores_errors_without_an_error_status(
    error: Exception,
):
    """Connection errors and timeouts carry no HTTP status and stay retryable."""
    from temporalio.google_genai._gemini_activity import _classify_status_error

    assert _classify_status_error(error) is None
    assert _classify_status_error(ValueError("boom")) is None


class _FakeGeminiHttpServer:
    """Local HTTP server that answers every request with one error status.

    Each answer takes ``seconds``.
    """

    def __init__(self, status: int, seconds: float = 0) -> None:
        self.hits: list[str] = []
        hits = self.hits
        body = json.dumps(
            {"error": {"code": status, "message": "fake error", "status": "FAKE"}}
        ).encode()

        class Handler(BaseHTTPRequestHandler):
            def _respond(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                if length:
                    self.rfile.read(length)
                hits.append(f"{self.command} {self.path}")
                time.sleep(seconds)
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_DELETE = _respond

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def start(self) -> None:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@contextmanager
def _gemini_client_failing_with(
    status: int, seconds: float = 0
) -> Generator[tuple[GeminiClient, list[str]], None, None]:
    """Yield a real ``genai.Client`` whose every HTTP request answers ``status``.

    Each answer takes ``seconds``.
    """
    server = _FakeGeminiHttpServer(status, seconds)
    server.start()
    try:
        yield (
            GeminiClient(
                api_key="fake-test-key",
                http_options=types.HttpOptions(base_url=server.url),
            ),
            server.hits,
        )
    finally:
        server.stop()


_INTERACTION_ID_REQ = _GeminiInteractionIdRequest(id="interactions/test-123")
_AGENT_ID_REQ = _GeminiInteractionIdRequest(id="test-agent")
_INTERACTION_REQ = _GeminiInteractionRequest(
    params={"model": "gemini-2.5-flash", "input": "hi"}
)

# (activity name, request) for every activity that does not go through
# gemini_api_client_async_request[_streamed].
_DIRECT_CALL_ACTIVITIES: list[tuple[str, Any]] = [
    ("gemini_interactions_create", _INTERACTION_REQ),
    ("gemini_interactions_create_streamed", _INTERACTION_REQ),
    ("gemini_interactions_get", _INTERACTION_ID_REQ),
    ("gemini_interactions_get_streamed", _INTERACTION_ID_REQ),
    ("gemini_interactions_delete", _INTERACTION_ID_REQ),
    ("gemini_interactions_cancel", _INTERACTION_ID_REQ),
    ("gemini_agents_create", _GeminiInteractionRequest(params={"id": "test-agent"})),
    ("gemini_agents_list", _GeminiInteractionRequest()),
    ("gemini_agents_get", _AGENT_ID_REQ),
    ("gemini_agents_delete", _AGENT_ID_REQ),
    (
        "gemini_files_upload",
        _GeminiUploadFileRequest(
            file_bytes=b"hello",
            config=types.UploadFileConfig(mime_type="text/plain"),
        ),
    ),
    ("gemini_files_download", _GeminiDownloadFileRequest(file="files/test-file")),
    ("gemini_files_register", _GeminiRegisterFilesRequest(uris=["gs://bucket/obj"])),
    (
        "gemini_file_search_stores_upload",
        _GeminiUploadToFileSearchStoreRequest(
            file_search_store_name="fileSearchStores/test-store",
            file_bytes=b"hello",
            config=types.UploadToFileSearchStoreConfig(mime_type="text/plain"),
        ),
    ),
]


async def _run_real_activity(
    gemini: GeminiClient,
    activity_name: str,
    req: Any,
    env: ActivityEnvironment | None = None,
) -> Any:
    """Run one real ``GeminiApiCaller`` activity against ``gemini``."""
    from google.auth.credentials import Credentials

    from temporalio.google_genai._gemini_activity import GeminiApiCaller

    class StaticCredentials(Credentials):
        def refresh(self, request: Any) -> None:
            self.token = "fake-token"

    caller = GeminiApiCaller(gemini, credentials=StaticCredentials())
    activities = {fn.__name__: fn for fn in caller.activities()}
    assert set(activities) == {name for name, _ in _ALL_ACTIVITIES}
    return await (env or ActivityEnvironment()).run(activities[activity_name], req)


def _heartbeat_counting_env(
    heartbeat_timeout: timedelta | None,
) -> tuple[ActivityEnvironment, list[Any]]:
    """Return an ``ActivityEnvironment`` and the list its heartbeats go to."""
    env = ActivityEnvironment()
    env.info = replace(env.info, heartbeat_timeout=heartbeat_timeout)
    heartbeats: list[Any] = []
    env.on_heartbeat = lambda *details: heartbeats.append(details)
    return env, heartbeats


_API_REQ = _GeminiApiRequest(
    http_method="post",
    path="models/gemini-2.5-flash:generateContent",
    request_dict={},
)
_ALL_ACTIVITIES: list[tuple[str, Any]] = [
    ("gemini_api_client_async_request", _API_REQ),
    ("gemini_api_client_async_request_streamed", _API_REQ),
    *_DIRECT_CALL_ACTIVITIES,
]


@pytest.mark.parametrize(
    ("heartbeat_timeout", "server_seconds", "heartbeats"),
    [
        (timedelta(milliseconds=200), 0.5, True),
        (timedelta(seconds=10), 0, False),
        (None, 0.1, False),
    ],
    ids=["slow-call", "short-call", "off"],
)
@pytest.mark.parametrize(
    ("activity_name", "req"),
    _ALL_ACTIVITIES,
    ids=[name for name, _ in _ALL_ACTIVITIES],
)
async def test_activity_heartbeats_on_a_timer(
    activity_name: str,
    req: Any,
    heartbeat_timeout: timedelta | None,
    server_seconds: float,
    heartbeats: bool,
):
    """Every activity heartbeats on a timer at half the heartbeat timeout.

    The first beat waits that long, so a short call sends none, and with no
    heartbeat timeout there are none at all. The fake server answers 400 after
    ``server_seconds``; only the heartbeats matter here.
    """
    env, sent = _heartbeat_counting_env(heartbeat_timeout)
    with _gemini_client_failing_with(400, server_seconds) as (gemini, _hits):
        with pytest.raises(ApplicationError):
            await _run_real_activity(gemini, activity_name, req, env)

    assert bool(sent) == heartbeats


async def test_interaction_stream_does_not_heartbeat_per_event():
    """A stream heartbeats on the timer only, not once per event."""
    env, sent = _heartbeat_counting_env(timedelta(seconds=10))
    result = await _run_real_activity(
        _mock_gemini_client([]),
        "gemini_interactions_create_streamed",
        _INTERACTION_REQ,
        env,
    )

    assert len(result.events) == 4
    assert sent == []


@pytest.mark.parametrize(
    ("activity_name", "req"),
    _DIRECT_CALL_ACTIVITIES,
    ids=[name for name, _ in _DIRECT_CALL_ACTIVITIES],
)
async def test_activity_permanent_http_error_is_non_retryable(
    activity_name: str, req: Any
):
    """A 400 from the Gemini API fails the activity without retrying.

    The Interactions and Agents resources raise the vendored client's
    ``BadRequestError``; Files and File Search stores raise
    ``genai.errors.ClientError``. Both must map to a non-retryable
    ``ApplicationError`` like ``models.generate_content`` does.
    """
    with _gemini_client_failing_with(400) as (gemini, _hits):
        with pytest.raises(ApplicationError) as exc_info:
            await _run_real_activity(gemini, activity_name, req)

    assert exc_info.value.non_retryable is True
    assert exc_info.value.type in ("BadRequestError", "ClientError")


@pytest.mark.parametrize("status", [401, 403, 404])
async def test_interactions_activity_auth_and_missing_errors_are_non_retryable(
    status: int,
):
    """Other permanent statuses are non-retryable and keep the error type."""
    expected_type = {
        401: "AuthenticationError",
        403: "PermissionDeniedError",
        404: "NotFoundError",
    }[status]
    with _gemini_client_failing_with(status) as (gemini, hits):
        with pytest.raises(ApplicationError) as exc_info:
            await _run_real_activity(
                gemini, "gemini_interactions_create", _INTERACTION_REQ
            )

    assert exc_info.value.non_retryable is True
    assert exc_info.value.type == expected_type
    assert len(hits) == 1


@pytest.mark.parametrize("status", [429, 503])
async def test_interactions_activity_transient_http_error_stays_retryable(
    status: int,
):
    """Rate limits and 5xx keep the activity's retry policy."""
    with _gemini_client_failing_with(status) as (gemini, _hits):
        with pytest.raises(ApplicationError) as exc_info:
            await _run_real_activity(
                gemini, "gemini_interactions_create", _INTERACTION_REQ
            )

    assert exc_info.value.non_retryable is False
    assert exc_info.value.type in ("RateLimitError", "InternalServerError")


@workflow.defn
class InteractionCreateFailureWorkflow:
    """Creates an interaction with the default retry policy (retry until timeout)."""

    @workflow.run
    async def run(self) -> str:
        client = TemporalAsyncClient(
            activity_config=ActivityConfig(
                schedule_to_close_timeout=timedelta(seconds=8),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(milliseconds=100),
                    backoff_coefficient=1.0,
                ),
            )
        )
        interaction = await client.interactions.create(
            model="gemini-2.5-flash", input="hi"
        )
        assert isinstance(interaction, Interaction)
        return str(interaction.id)


async def test_workflow_fails_fast_on_permanent_interactions_error(client: Client):
    """A 400 from the Interactions API fails the workflow after one attempt."""
    with _gemini_client_failing_with(400) as (gemini, hits):
        config = client.config()
        config["plugins"] = [GoogleGenAIPlugin(gemini)]
        new_client = Client(**config)

        async with new_worker(new_client, InteractionCreateFailureWorkflow) as worker:
            with pytest.raises(WorkflowFailureError) as exc_info:
                await new_client.execute_workflow(
                    InteractionCreateFailureWorkflow.run,
                    id=f"gemini-interactions-400-{uuid.uuid4()}",
                    task_queue=worker.task_queue,
                )

    activity_error = exc_info.value.cause
    assert isinstance(activity_error, ActivityError)
    cause = activity_error.cause
    assert isinstance(cause, ApplicationError)
    assert cause.non_retryable is True
    assert cause.type == "BadRequestError"
    assert len(hits) == 1


def test_google_genai_error_is_application_error():
    """GoogleGenAIError is an ApplicationError so existing handling still works."""
    assert issubclass(GoogleGenAIError, ApplicationError)


# ===========================================================================
# Replay determinism + side-effect (activity scheduling) tests
# ===========================================================================


def _replay_plugin() -> GoogleGenAIPlugin:
    """Build a real plugin instance for the Replayer.

    Replay never executes activities, so a fake-key client is sufficient.
    What matters is that the Replayer uses the plugin's data converter,
    sandbox passthrough, and workflow runner — the same configuration that
    runs in production — so a history recorded by the plugin replays under
    it without nondeterminism.
    """
    return GoogleGenAIPlugin(GeminiClient(api_key="fake-test-key"))


async def test_replay_simple_generate(client: Client):
    """A recorded simple generate_content history replays deterministically."""
    new_client, _ = apply_plugin(client, [make_text_response("Hello from Gemini!")])

    async with new_worker(new_client, SimpleGenerateWorkflow) as worker:
        handle = await new_client.start_workflow(
            SimpleGenerateWorkflow.run,
            "Say hello",
            id=f"gemini-replay-simple-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )
        await handle.result()
        history = await handle.fetch_history()

    await Replayer(
        workflows=[SimpleGenerateWorkflow],
        plugins=[_replay_plugin()],
    ).replay_workflow(history)


async def test_replay_tool_loop(client: Client):
    """The in-workflow AFC tool loop replays deterministically.

    The Gemini SDK's automatic-function-calling loop runs inside the
    workflow, interleaving multiple activity calls with SDK-side request
    formatting.  That makes it the replay path most likely to surface
    nondeterminism, so the recorded history is replayed under the real
    plugin to prove the loop is replay-safe.
    """
    tool_tracker = ToolCallTracker()
    new_client, _ = apply_plugin(
        client,
        [
            make_function_call_response("get_weather", {"city": "Tokyo"}),
            make_function_call_response(
                "get_weather_country", {"city": "Paris", "country": "France"}
            ),
            make_text_response("Tokyo is sunny; Paris is rainy."),
        ],
    )

    async with new_worker(
        new_client,
        MultipleToolsWorkflow,
        activities=[tool_tracker.get_weather, tool_tracker.get_weather_country],
    ) as worker:
        handle = await new_client.start_workflow(
            MultipleToolsWorkflow.run,
            "Compare Tokyo and Paris weather",
            id=f"gemini-replay-tools-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )
        await handle.result()
        history = await handle.fetch_history()

    await Replayer(
        workflows=[MultipleToolsWorkflow],
        plugins=[_replay_plugin()],
    ).replay_workflow(history)


async def test_side_effects_activity_scheduling(client: Client):
    """Each Gemini API call and tool call schedules exactly one activity.

    Runs with ``max_cached_workflows=0`` so the workflow is evicted and
    replayed from history between tasks — any nondeterminism in the
    in-workflow AFC loop would fail the run — then asserts the exact number
    of ``ActivityTaskScheduled`` events per activity type.  The multi-tool
    workflow issues three generate_content calls (initial + one per tool
    result) and one activity per tool invocation.
    """
    tool_tracker = ToolCallTracker()
    new_client, _ = apply_plugin(
        client,
        [
            make_function_call_response("get_weather", {"city": "Tokyo"}),
            make_function_call_response(
                "get_weather_country", {"city": "Paris", "country": "France"}
            ),
            make_text_response("Tokyo is sunny; Paris is rainy."),
        ],
    )

    async with new_worker(
        new_client,
        MultipleToolsWorkflow,
        activities=[tool_tracker.get_weather, tool_tracker.get_weather_country],
        max_cached_workflows=0,
    ) as worker:
        handle = await new_client.start_workflow(
            MultipleToolsWorkflow.run,
            "Compare Tokyo and Paris weather",
            id=f"gemini-side-effects-{uuid.uuid4()}",
            task_queue=worker.task_queue,
        )
        await handle.result()

        scheduled: dict[str, int] = {}
        async for e in handle.fetch_history_events():
            if e.HasField("activity_task_scheduled_event_attributes"):
                name = e.activity_task_scheduled_event_attributes.activity_type.name
                scheduled[name] = scheduled.get(name, 0) + 1

    assert scheduled == {
        "gemini_api_client_async_request": 3,
        "get_weather": 1,
        "get_weather_country": 1,
    }


def test_plugin_reports_package_version() -> None:
    plugin = GoogleGenAIPlugin(GeminiClient(api_key="fake-test-key"))
    assert plugin.version() == importlib.metadata.version("temporalio-google-genai")
