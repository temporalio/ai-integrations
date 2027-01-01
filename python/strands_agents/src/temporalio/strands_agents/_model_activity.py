import sys
import time
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Callable,
    Generator,
    Mapping,
)
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from botocore.exceptions import ClientError
from botocore.retries.standard import (
    OrRetryChecker,
    RetryContext,
    ThrottledRetryableChecker,
    TransientRetryableChecker,
)
from strands.models import Model
from strands.types.streaming import StreamEvent

from temporalio import activity
from temporalio.api.common.v1 import Payload
from temporalio.contrib.workflow_streams import WorkflowStreamClient
from temporalio.converter import PayloadConverter
from temporalio.exceptions import ApplicationError
from temporalio.strands_agents._bytes_values import (
    blank_event,
    decode_messages,
    encode_event,
    encode_messages,
)
from temporalio.strands_agents._heartbeat_decorator import auto_heartbeater


# Fields are typed as Any because strands TypedDicts (Message, ToolSpec) use
# NotRequired, which Python < 3.11's get_type_hints leaks through unchanged
# and the default JSON converter then fails to deserialize. Values flow
# through unchanged to ``Model.stream`` which accepts the raw dicts.
#
# Messages can hold ``bytes`` (image and document sources), which the JSON
# payload converter cannot carry: it fails on non-UTF-8 bytes and turns ASCII
# bytes into ``str``. ``__post_init__`` therefore tags the ``bytes`` fields as
# base64 (see ``_bytes_values``), and ``_stream`` restores them before the model
# sees the messages. Messages without bytes encode to the same JSON as before.
@dataclass
class _InvokeModelInput:
    model_name: str | None
    messages: Any
    invocation_state: dict[str, Any] = field(default_factory=dict)
    tool_specs: Any = None
    system_prompt: str | None = None
    tool_choice: Any = None
    system_prompt_content: Any = None
    # Sent only to the stateful model activities: the agent's model state, such
    # as the last response id.
    model_state: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.messages = encode_messages(self.messages)


@dataclass
class _InvokeModelResult:
    """A stateful model's events and its updated model state."""

    events: list[dict[str, Any]]
    model_state: dict[str, Any]


@dataclass
class _StreamingInvokeModelInput(_InvokeModelInput):
    streaming_topic: str = ""
    streaming_batch_interval_seconds: float = 0.1


@dataclass
class _ModelConfigInput:
    model_name: str | None


@dataclass
class _ModelConfig:
    """The Worker model's settings that Strands reads in Workflow code.

    Only these fields cross into History: a provider config can hold
    credentials or clients.
    """

    model_id: str | None = None
    context_window_limit: int | None = None
    stateful: bool = False


class ModelActivity:
    """Holds the registered model factories and exposes the model activities."""

    def __init__(
        self,
        factories: dict[str, Callable[[], Model]],
        *,
        default_name: str | None = None,
    ) -> None:
        """Store the factories; models are constructed lazily on first use.

        ``default_name`` is set only by the plugin's own auto-registered
        ``BedrockModel`` default. User-supplied ``models`` leave it ``None``,
        which forces every ``TemporalAgent`` to specify ``model=`` explicitly.
        """
        self._factories = factories
        self._default_name = default_name
        self._models: dict[str, Model] = {}

    def _get_model(self, name: str | None) -> Model:
        if name is None:
            if self._default_name is None:
                raise ValueError(
                    f"TemporalAgent was constructed without an explicit `model`, "
                    f"but the plugin was configured with user-supplied `models=`. "
                    f"Pass model='...' to TemporalAgent. "
                    f"Known: {sorted(self._factories)}"
                )
            name = self._default_name
        if name not in self._models:
            if name not in self._factories:
                raise ValueError(
                    f"Unknown model name {name!r}. Known: {sorted(self._factories)}"
                )
            start = time.monotonic()
            self._models[name] = self._factories[name]()
            _warn_if_slower_than_heartbeat(name, time.monotonic() - start)
        return self._models[name]

    @activity.defn(name="strands_get_model_config")
    async def get_model_config(self, input: _ModelConfigInput) -> _ModelConfig:
        """Return the named model's id and context window limit."""
        model = self._get_model(input.model_name)
        config = model.get_config()
        model_id = (
            config.get("model_id")
            if isinstance(config, dict)
            else getattr(config, "model_id", None)
        )
        limit = model.context_window_limit
        return _ModelConfig(
            model_id=model_id if isinstance(model_id, str) else None,
            context_window_limit=limit if isinstance(limit, int) else None,
            stateful=bool(model.stateful),
        )

    @activity.defn
    @auto_heartbeater
    async def invoke_model(self, input: _InvokeModelInput) -> list[dict[str, Any]]:
        """Run the named model and return its stream events as a list.

        Events that carry ``bytes`` (``redactedContent``) are returned with
        that value tagged as base64; ``TemporalModel`` restores it. The result
        is typed as plain dicts because the tagged form would not validate
        against ``StreamEvent``, whose ``redactedContent`` is ``bytes``.
        """
        model = self._get_model(input.model_name)
        return [encode_event(event) async for event in _stream(model, input)]

    @activity.defn
    @auto_heartbeater
    async def invoke_model_streaming(
        self, input: _StreamingInvokeModelInput
    ) -> list[dict[str, Any]]:
        """Run the named model and publish each stream event to a WorkflowStream.

        The list this returns, which the workflow receives, carries ``bytes`` in
        their tagged form. The topic does not: subscribers are typed with
        ``StreamEvent`` (see the README), where ``redactedContent`` is ``bytes``,
        so each event is published as the payload converter writes it. See
        ``_topic_payload``.
        """
        model = self._get_model(input.model_name)
        return await _publish(_stream(model, input), input)

    # Stateful calls use their own activity types. A worker without stateful
    # support does not register them, so it cannot take such a call, drop the
    # model state and return no updated state while the agent clears its
    # messages: the call fails there and is retried until a worker with
    # stateful support takes it.
    @activity.defn(name="strands_invoke_stateful_model")
    @auto_heartbeater
    async def invoke_stateful_model(
        self, input: _InvokeModelInput
    ) -> _InvokeModelResult:
        """Run a stateful model with the agent's model state; return events and the updated state."""
        model = self._get_model(input.model_name)
        state = dict(input.model_state or {})
        events = [encode_event(event) async for event in _stream(model, input, state)]
        return _InvokeModelResult(events=events, model_state=state)

    @activity.defn(name="strands_invoke_stateful_model_streaming")
    @auto_heartbeater
    async def invoke_stateful_model_streaming(
        self, input: _StreamingInvokeModelInput
    ) -> _InvokeModelResult:
        """Run a stateful model, publish each stream event, and return events and the updated state."""
        model = self._get_model(input.model_name)
        state = dict(input.model_state or {})
        events = await _publish(_stream(model, input, state), input)
        return _InvokeModelResult(events=events, model_state=state)


def _warn_if_slower_than_heartbeat(name: str, seconds: float) -> None:
    """Say why a heartbeat timeout may follow a slow model factory.

    The factory runs on the worker's event loop, so the heartbeat timer can't
    run while it builds the model.
    """
    timeout = activity.info().heartbeat_timeout if activity.in_activity() else None
    if timeout and seconds >= timeout.total_seconds():
        activity.logger.warning(
            "Building model %r took %.1f s, longer than this Activity's %g s "
            "heartbeat timeout. The factory blocks the event loop, so no heartbeat "
            "went out and this attempt may fail with a heartbeat timeout. The next "
            "attempt reuses the built model. Make the factory faster, or set a "
            "longer heartbeat_timeout (or None).",
            name,
            seconds,
            timeout.total_seconds(),
        )


async def _publish(
    stream: AsyncIterable[StreamEvent], input: _StreamingInvokeModelInput
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    client = WorkflowStreamClient.from_within_activity(
        batch_interval=timedelta(seconds=input.streaming_batch_interval_seconds),
    )
    converter = activity.client().data_converter.payload_converter
    topic = client.topic(input.streaming_topic)
    async with client:
        async for event in stream:
            events.append(encode_event(event))
            topic.publish(_topic_payload(event, converter))
    return events


def _topic_payload(event: StreamEvent, converter: PayloadConverter) -> Payload:
    """Encode ``event`` for the streaming topic the way a ``StreamEvent`` subscriber reads it.

    A subscriber typed with ``StreamEvent`` validates ``redactedContent`` as
    ``bytes``. The raw event is what every subscriber has always received: the
    default converter writes the bytes as a list of ints and the Pydantic
    converter as a UTF-8 string, and the type hint turns either back into
    ``bytes``. The tagged form would fail that validation and end the
    subscription, so it is not used here.

    The default converter carries any ``bytes``. The Pydantic converter fails on
    bytes that are not UTF-8, and no ``StreamEvent`` subscriber could read them
    back anyway (it turns strings into ``bytes`` by UTF-8 only). Those events are
    published with ``redactedContent`` emptied, so the activity does not fail and
    the subscription goes on; the workflow still receives the real bytes in the
    activity result.
    """
    try:
        return converter.to_payload(event)
    except Exception:
        blanked = blank_event(event)
        if blanked == event:
            raise
        return converter.to_payload(blanked)


def _is_retryable_status(status: int) -> bool:
    """The statuses the google_adk plugin and the TypeScript and Java ADK plugins also retry."""
    return status in (408, 409, 429) or status >= 500


# The error codes botocore's standard retry mode retries whatever the HTTP
# status, such as ``Throttling`` or ``RequestThrottledException``, which Bedrock
# can send with a 400. Strands turns only ``ThrottlingException`` into
# ``ModelThrottledException`` and re-raises the others.
_RETRYABLE_AWS_ERROR_CODES = OrRetryChecker(
    [ThrottledRetryableChecker(), TransientRetryableChecker()]
)


def _is_retryable_aws_error_code(err: ClientError) -> bool:
    context = RetryContext(attempt_number=1, parsed_response=dict(err.response))
    return _RETRYABLE_AWS_ERROR_CODES.is_retryable(context)


def _should_retry_header(err: Exception) -> bool | None:
    """The provider's own retry decision, which the OpenAI and Anthropic clients follow.

    Their errors carry the httpx response, and an ``x-should-retry`` of ``true``
    or ``false`` decides before the status does, as in the openai_agents plugin.
    """
    headers = getattr(getattr(err, "response", None), "headers", None)
    if not isinstance(headers, Mapping):
        return None
    value = headers.get("x-should-retry")
    if value == "true":
        return True
    if value == "false":
        return False
    return None


def _http_status(err: Exception) -> object:
    if isinstance(err, ClientError):
        # An error event in a Bedrock response stream (EventStreamError) comes
        # after a 200 response and has no response metadata, so it has no status.
        return err.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    # Strands' GeminiModel re-raises google-genai's errors, which carry the status
    # in ``code``. The module is loaded whenever such an error exists.
    genai_errors = sys.modules.get("google.genai.errors")
    if genai_errors is not None and isinstance(err, genai_errors.APIError):
        return getattr(err, "code", None)
    status = getattr(err, "status_code", None)
    if isinstance(status, int):
        return status
    # Strands' LlamaCppModel re-raises httpx's HTTPStatusError, which carries the
    # status only on its response.
    return getattr(getattr(err, "response", None), "status_code", None)


@contextmanager
def _classify_model_errors() -> Generator[None, None, None]:
    """Raise a model's HTTP error as an ``ApplicationError`` Temporal can act on.

    Strands' models raise their own exceptions only for throttling and context
    window overflow, and re-raise other provider errors unchanged: botocore's
    ``ClientError`` from ``BedrockModel``, with the status in its response
    metadata, google-genai's ``APIError`` from ``GeminiModel``, with the status in
    ``code``, httpx's ``HTTPStatusError`` from ``LlamaCppModel``, with the status
    on its response, and the ``status_code`` errors of the OpenAI, Anthropic and
    other SDKs. A permanent status is non-retryable, so the Workflow fails instead of
    re-sending a request that cannot succeed. An ``x-should-retry`` response
    header of ``true`` or ``false``, which the OpenAI and Anthropic SDKs follow,
    decides before the status, and a botocore error code that botocore itself
    retries, such as ``Throttling``, stays retryable on any status. Errors without
    an HTTP status, including Strands' own exceptions, are re-raised unchanged.
    """
    try:
        yield
    except Exception as err:
        status = _http_status(err)
        if isinstance(status, bool) or not isinstance(status, int) or status < 400:
            raise
        retryable = _should_retry_header(err)
        if retryable is None:
            retryable = _is_retryable_status(status) or (
                isinstance(err, ClientError) and _is_retryable_aws_error_code(err)
            )
        raise ApplicationError(
            str(err),
            type=type(err).__name__,
            non_retryable=not retryable,
        ) from err


async def _stream(
    model: Model, input: _InvokeModelInput, model_state: dict[str, Any] | None = None
) -> AsyncIterator[StreamEvent]:
    kwargs: dict[str, Any] = {}
    if model_state is not None:
        kwargs["model_state"] = model_state
    with _classify_model_errors():
        async for event in model.stream(
            decode_messages(input.messages),
            input.tool_specs,
            input.system_prompt,
            tool_choice=input.tool_choice,
            system_prompt_content=input.system_prompt_content,
            invocation_state=input.invocation_state,
            **kwargs,
        ):
            yield event
