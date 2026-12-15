"""The model Activities: one provider round trip per Activity."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import wraps
from typing import Any, TypeVar, cast

from agent_framework import (
    ChatResponseUpdate,
    Content,
    ResponseStream,
    SupportsChatGetResponse,
)

from temporalio import activity
from temporalio.contrib.workflow_streams import WorkflowStreamClient
from temporalio.converter import PayloadConverter
from temporalio.exceptions import ApplicationError
from temporalio.microsoft_agent_framework import _serde
from temporalio.service import RPCError, RPCStatusCode

INVOKE_MODEL = "microsoft_agent_framework.invoke_model"
INVOKE_MODEL_STREAMING = "microsoft_agent_framework.invoke_model_streaming"
STREAM_ERROR_TYPE = "MicrosoftAgentFrameworkStreamError"
"""``ApplicationError.type`` of a streaming call whose updates did not all reach the topic."""
UNKNOWN_CHAT_CLIENT_TYPE = "MicrosoftAgentFrameworkUnknownChatClient"
"""``ApplicationError.type`` of a call for a model name the worker does not know."""
CHAT_CLIENT_FACTORY_ERROR_TYPE = "MicrosoftAgentFrameworkChatClientFactoryError"
"""``ApplicationError.type`` of a call whose chat client factory raised (retryable) or returned ``None`` (not)."""
MCP_CLIENT_FACTORY_ERROR_TYPE = "MicrosoftAgentFrameworkMCPClientFactoryError"
"""``ApplicationError.type`` of an MCP Activity whose client factory raised (retryable) or returned no ``mcp.Client`` (not)."""

ChatClientFactory = Callable[[], SupportsChatGetResponse[Any]]


@dataclass
class InvokeModelInput:
    """One model round trip: the model name and the serialized request."""

    model: str
    messages: list[dict[str, Any]]
    options: dict[str, Any] = field(default_factory=dict)
    kwargs: dict[str, Any] = field(default_factory=dict)
    """The run's ``client_kwargs``, such as ``extra_headers``, for the provider client."""


@dataclass
class InvokeModelStreamingInput(InvokeModelInput):
    """A streamed round trip, optionally published to a workflow stream topic."""

    streaming_topic: str | None = None
    streaming_batch_interval_seconds: float = 0.1


F = TypeVar("F", bound=Callable[..., Any])


def auto_heartbeater(fn: F) -> F:
    """Heartbeat at half the Activity's heartbeat timeout while ``fn`` runs."""

    @wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        heartbeat_timeout = activity.info().heartbeat_timeout
        heartbeat_task: asyncio.Task[None] | None = None
        if heartbeat_timeout:
            heartbeat_task = asyncio.create_task(
                _heartbeat_every(heartbeat_timeout.total_seconds() / 2)
            )
        try:
            return await fn(*args, **kwargs)
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                # Let the cancellation land so no task outlives the Activity.
                await asyncio.wait([heartbeat_task])

    return cast(F, wrapper)


async def _heartbeat_every(delay: float) -> None:
    while True:
        await asyncio.sleep(delay)
        activity.heartbeat()


def _is_retryable_status(status: int) -> bool:
    return status in (408, 409, 429) or status >= 500


def _status_error(exc: BaseException) -> tuple[BaseException, int] | None:
    """Return the first exception in the cause chain that carries an HTTP status."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "status_code", None)
        if (
            isinstance(status, int)
            and not isinstance(status, bool)
            and 400 <= status < 600
        ):
            return current, status
        current = current.__cause__
    return None


def _headers(exc: BaseException) -> dict[str, str]:
    headers: Any = getattr(exc, "headers", None)
    if headers is None:
        headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return {}
    try:
        return {str(k).lower(): str(v) for k, v in dict(headers).items()}
    except (TypeError, ValueError):
        return {}


MAX_RETRY_AFTER = timedelta(seconds=60)
"""The longest retry delay taken from a ``Retry-After`` hint; a longer hint is capped here."""


def _retry_after(headers: Mapping[str, str]) -> timedelta | None:
    """Read the retry hint: ``retry-after-ms``, else ``retry-after`` as seconds or an HTTP-date.

    Both forms parse as floats; a value that does not parse falls through to
    the next form. A past date or a non-positive value is no hint, so the
    retry policy's own backoff applies, and the delay is capped at
    ``MAX_RETRY_AFTER`` so a server's hint cannot hold a retry for hours.
    """
    seconds = _seconds(headers.get("retry-after-ms"))
    if seconds is not None:
        seconds /= 1000
    else:
        value = headers.get("retry-after")
        seconds = _seconds(value)
        if seconds is None and value is not None:
            seconds = _seconds_until(value)
    if seconds is None or seconds <= 0:
        return None
    return min(timedelta(seconds=seconds), MAX_RETRY_AFTER)


def _seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _seconds_until(value: str) -> float | None:
    """Return the seconds until an HTTP-date, or ``None`` when ``value`` is not one."""
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (when - datetime.now(timezone.utc)).total_seconds()


def classify_provider_error(exc: Exception) -> ApplicationError | None:
    """Map a provider error with an HTTP status onto Temporal's retry contract.

    Agent Framework wraps provider SDK errors in ``ChatClientException`` with
    the SDK error as ``__cause__``, so the chain is walked for a
    ``status_code``. 408, 409, 429 and 5xx stay retryable, with
    ``next_retry_delay`` from ``retry-after-ms`` or ``retry-after`` (seconds,
    including fractions, or an HTTP-date; capped at ``MAX_RETRY_AFTER``) and
    ``x-should-retry`` honored; other 4xx are non-retryable. Returns ``None``
    for an error without a status, which stays retryable as it is.
    """
    found = _status_error(exc)
    if found is None:
        return None
    cause, status = found
    headers = _headers(cause)
    retryable = _is_retryable_status(status)
    should_retry = headers.get("x-should-retry")
    if should_retry == "false":
        retryable = False
    elif should_retry == "true":
        retryable = True
    return ApplicationError(
        str(exc),
        type=type(cause).__name__,
        non_retryable=not retryable,
        next_retry_delay=_retry_after(headers),
    )


@contextmanager
def _classify_provider_errors(model: str) -> Generator[None, None, None]:
    try:
        yield
    except Exception as err:
        translated = classify_provider_error(err)
        if translated is None:
            raise
        log = (
            activity.logger.error
            if translated.non_retryable
            else activity.logger.warning
        )
        log(
            "Model %r failed with %s (HTTP status error, %s)",
            model,
            translated.type,
            "not retried" if translated.non_retryable else "retried",
        )
        raise translated from err


_CORRECTION_BATCH_BYTES = 1024 * 1024
"""Encoded size at which a batch of corrections is sent.

Counted as the Signal carries it, with each item's topic and envelope, which
leaves room under the server's default 2 MiB payload limit.
"""


def _encoded_entry_bytes(
    converter: PayloadConverter, topic: str, value: dict[str, Any]
) -> int:
    """Return the bytes ``value`` adds to a stream publish Signal.

    The stream converts each item to a ``Payload`` with the Activity's
    converter and sends it base64-encoded next to its topic name, in the JSON
    of the Signal's argument.
    """
    payload = converter.to_payloads([value])[0]
    envelope = len(json.dumps({"topic": topic, "data": ""})) + len(",")
    return envelope + 4 * math.ceil(payload.ByteSize() / 3)


async def _publish_corrections(
    stream: WorkflowStreamClient,
    topic: str,
    publish: Callable[[dict[str, Any]], None],
    corrections: list[dict[str, Any]],
) -> None:
    """Publish one call's corrections after its updates, in batches of bounded size.

    A correction repeats a whole update. In the batch of the updates still
    buffered it could push a stream over the payload limit that fits without
    it, so those updates are sent first, and the corrections follow in
    batches of at most ``_CORRECTION_BATCH_BYTES`` encoded; a larger
    correction is a batch of its own, as its update was at most.
    """
    if not corrections:
        return
    await stream.flush()
    converter = activity.payload_converter()
    batch_bytes = 0
    for correction in corrections:
        size = _encoded_entry_bytes(converter, topic, correction)
        if batch_bytes and batch_bytes + size > _CORRECTION_BATCH_BYTES:
            await stream.flush()
            batch_bytes = 0
        publish(correction)
        batch_bytes += size


def _stream_publish_error(err: Exception, model: str, topic: str) -> ApplicationError:
    """Fail a streaming call whose updates did not all reach the topic.

    A retry calls the model again, so the error is non-retryable when the
    retry would fail the same way: the server refused the batch as invalid
    (over the payload size limit, or past the run's Signal limit) or as over
    its gRPC message limit. Other failures, such as a server outage, stay
    retryable.
    """
    # The gRPC message size limit arrives as RESOURCE_EXHAUSTED with no status
    # of its own, so the message text tells it apart from rate limiting; the
    # Google ADK plugin matches the same text.
    non_retryable = isinstance(err, RPCError) and (
        err.status == RPCStatusCode.INVALID_ARGUMENT
        or (
            err.status == RPCStatusCode.RESOURCE_EXHAUSTED
            and "larger than max" in err.message
        )
    )
    return ApplicationError(
        f"model {model!r}: publish streamed updates to topic {topic!r}: {err}",
        type=STREAM_ERROR_TYPE,
        non_retryable=non_retryable,
    )


def _max_retries(client: Any) -> int:
    """Return the provider SDK's own retry count when the client exposes one.

    Agent Framework's OpenAI clients keep the SDK client on ``client``; the
    attribute is read by duck typing so no provider package is imported here.
    """
    for candidate in (client, getattr(client, "client", None)):
        retries = getattr(candidate, "max_retries", None)
        if isinstance(retries, int) and not isinstance(retries, bool):
            return retries
    return 0


class ChatClientActivities:
    """Holds the worker-side chat client factories and exposes the model Activities.

    Factories are called on first use and cached for the worker's lifetime, so
    credentials and connections never enter workflow history.
    """

    def __init__(
        self,
        factories: Mapping[str, ChatClientFactory],
        *,
        hosted_mcp_headers: Mapping[str, _serde.HostedMCPHeaders] | None = None,
    ) -> None:
        """Store the factories keyed by the model names workflows use.

        ``hosted_mcp_headers`` holds the headers of hosted MCP tools, keyed by
        the server's label or URL, which the Activities add to the tool before
        the provider call so they never leave the worker.
        """
        self._factories = dict(factories)
        self._clients: dict[str, SupportsChatGetResponse[Any]] = {}
        self._hosted_mcp_headers = dict(hosted_mcp_headers or {})

    def _client(self, model: str) -> SupportsChatGetResponse[Any]:
        client = self._clients.get(model)
        if client is not None:
            return client
        factory = self._factories.get(model)
        if factory is None:
            known = sorted(self._factories) or "no names"
            raise ApplicationError(
                f"No chat client named {model!r} is registered on this worker; "
                f"MicrosoftAgentFrameworkPlugin(chat_clients=...) knows {known}.",
                type=UNKNOWN_CHAT_CLIENT_TYPE,
                non_retryable=True,
            )
        try:
            # Typed as Any: a factory can return None, which is checked below.
            built: Any = factory()
        except Exception as err:
            # A factory can fail for a while (a secret store or a token
            # endpoint that is down, one worker of many without its
            # environment), so the attempt fails retryably: the call's retry
            # policy or schedule-to-close timeout bounds the wait, another
            # worker can pick the attempt up, and the worker log says why.
            activity.logger.error(
                "Chat client factory for %r raised %s: %s",
                model,
                type(err).__name__,
                err,
            )
            raise ApplicationError(
                f"The chat client factory for {model!r} raised "
                f"{type(err).__name__}: {err}",
                type=CHAT_CLIENT_FACTORY_ERROR_TYPE,
                non_retryable=False,
            ) from err
        if built is None:
            # Wrong on every attempt: fail the run now.
            raise ApplicationError(
                f"The chat client factory for {model!r} returned None instead of a "
                "chat client.",
                type=CHAT_CLIENT_FACTORY_ERROR_TYPE,
                non_retryable=True,
            )
        client = built
        self._clients[model] = client
        retries = _max_retries(client)
        if retries > 0:
            activity.logger.warning(
                "Chat client %r retries %d times inside the provider SDK; disable "
                "those retries (for example AsyncOpenAI(max_retries=0)) so Temporal "
                "owns retries.",
                model,
                retries,
            )
        return client

    @activity.defn(name=INVOKE_MODEL)
    @auto_heartbeater
    async def invoke_model(self, input: InvokeModelInput) -> dict[str, Any]:
        """Run one model round trip and return the serialized ``ChatResponse``."""
        client = self._client(input.model)
        messages = _serde.load_messages(input.messages)
        options = _serde.load_options(input.options, self._hosted_mcp_headers)
        with _classify_provider_errors(input.model):
            response = await client.get_response(
                messages, options=options, client_kwargs=input.kwargs
            )
        return _serde.dump_response(response)

    @activity.defn(name=INVOKE_MODEL_STREAMING)
    @auto_heartbeater
    async def invoke_model_streaming(
        self, input: InvokeModelStreamingInput
    ) -> list[dict[str, Any]]:
        """Run one streamed round trip and return the recorded updates.

        The record holds one entry per function call, usage or finish update
        and one entry per run of text (see ``_serde.StreamRecorder``). With
        ``streaming_topic`` set, every provider update is also published to
        that topic on the workflow's ``WorkflowStream`` as it arrives, batched
        at ``streaming_batch_interval_seconds``, and each update the provider
        client's finalizer changed afterwards is published again as a
        correction (``_serde.update_correction``).
        """
        client = self._client(input.model)
        messages = _serde.load_messages(input.messages)
        options = _serde.load_options(input.options, self._hosted_mcp_headers)

        async def consume(
            publish: Callable[[dict[str, Any]], None] | None,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            """Return the call's record and the corrections its topic is owed."""
            recorder = _serde.StreamRecorder()
            with _classify_provider_errors(input.model):
                stream = client.get_response(
                    messages, stream=True, options=options, client_kwargs=input.kwargs
                )
                # A client may return a plain async iterator. It has no finalizer
                # to wait for, and it may reuse one update object across yields,
                # so each update is recorded as it arrives.
                finalized = isinstance(stream, ResponseStream)
                held: list[tuple[ChatResponseUpdate, list[tuple[Content, Any]]]] = []
                # What the topic got for each held update, None for a dropped one.
                published: list[dict[str, Any] | None] = []
                async for update in stream:
                    if finalized:
                        # Read here: the stream runs its finalizer as it ends.
                        held.append((update, _serde.merge_modes(update)))
                        if publish is None:
                            continue
                    serialized = recorder.add(update)
                    if finalized:
                        published.append(serialized)
                    if serialized is not None and publish is not None:
                        publish(serialized)
                if not finalized:
                    return recorder.updates, []
                # The provider client's finalizer completes the updates in
                # place (the OpenAI Responses client adds MCP search and Azure
                # AI Search citation metadata and pairs completed computer
                # calls). The workflow can only rebuild the response from the
                # record, so the record is taken after it.
                await stream.get_final_response()
            # Building the response also clears ``merge_mode`` in place. The
            # record keeps the mode each update streamed with, as the topic does.
            # The topic got each update before the finalizer ran, so an update
            # it completed is owed a correction. A client that reuses one
            # update object, or one content in several updates, changes it
            # between yields and the topic already got each state as it
            # arrived, so only the last update that carries it can differ
            # because of the finalizer.
            record = _serde.StreamRecorder()
            corrections: list[dict[str, Any]] = []
            count = sum(sent is not None for sent in published)
            last_yield: dict[int, int] = {}
            for position, (update, _) in enumerate(held):
                last_yield[id(update)] = position
                for content in update.contents:
                    last_yield[id(content)] = position
            index = 0
            for position, (update, modes) in enumerate(held):
                with _serde.streamed_merge_modes(modes):
                    final = record.add(update)
                if publish is None:
                    continue
                sent = published[position]
                if sent is None:
                    continue
                if (
                    final is not None
                    and final != sent
                    and last_yield[id(update)] == position
                    and all(last_yield[id(c)] == position for c in update.contents)
                ):
                    corrections.append(_serde.update_correction(index, count, final))
                index += 1
            return record.updates, corrections

        if input.streaming_topic is None:
            record, _ = await consume(None)
            return record

        # A batch goes out on the interval or at 256 updates, whichever comes
        # first, so a burst of token deltas stays under the payload limit.
        stream = WorkflowStreamClient.from_within_activity(
            batch_interval=timedelta(seconds=input.streaming_batch_interval_seconds),
            max_batch_size=256,
        )
        topic = stream.topic(input.streaming_topic)
        # The stream's exit sends the last batch and raises the error of a
        # batch the background flush failed to send; either way subscribers
        # missed updates, so the call fails instead of returning as if they
        # had. A model error, or the Activity's cancellation, stays the error.
        await stream.__aenter__()
        try:
            record, corrections = await consume(topic.publish)
        except BaseException:
            with suppress(Exception):
                await stream.__aexit__(None, None, None)
            raise
        try:
            try:
                await _publish_corrections(
                    stream, input.streaming_topic, topic.publish, corrections
                )
            finally:
                await stream.__aexit__(None, None, None)
        except Exception as err:
            raise _stream_publish_error(
                err, input.model, input.streaming_topic
            ) from err
        return record
