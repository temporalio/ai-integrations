"""Parameters for configuring Temporal activity execution for model calls."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from agents import Agent, TResponseInputItem

from temporalio.common import Priority, RetryPolicy
from temporalio.workflow import ActivityCancellationType, VersioningIntent


class ModelSummaryProvider(ABC):
    """Abstract base class for providing model summaries. Essentially just a callable,
    but the arguments are sufficiently complex to benefit from names.
    """

    @abstractmethod
    def provide(
        self,
        agent: Agent[Any] | None,
        instructions: str | None,
        input: str | list[TResponseInputItem],
    ) -> str:
        """Given the provided information, produce a summary for the model invocation activity."""
        pass


@dataclass
class ModelActivityParameters:
    """Parameters for configuring Temporal activity execution for model calls.

    This class encapsulates all the parameters that can be used to configure
    how Temporal activities are executed when making model calls through the
    OpenAI Agents integration.
    """

    task_queue: str | None = None
    """Specific task queue to use for model activities."""

    schedule_to_close_timeout: timedelta | None = None
    """Maximum time from scheduling to completion."""

    schedule_to_start_timeout: timedelta | None = None
    """Maximum time from scheduling to starting."""

    start_to_close_timeout: timedelta | None = timedelta(seconds=60)
    """Maximum time for the activity to complete."""

    heartbeat_timeout: timedelta | None = timedelta(seconds=10)
    """Maximum time between heartbeats. The model activities heartbeat on a
    timer at half this timeout, so a cancel reaches a running model call, and a
    lost worker is noticed, within about this long. It doesn't catch a slow
    model call. Set it to ``None`` to turn heartbeats off; a cancel then doesn't
    reach a running model call. For streaming, that includes the cancel when a
    parallel input guardrail trips, so the activity keeps publishing to
    ``streaming_topic``."""

    retry_policy: RetryPolicy | None = None
    """Policy for retrying failed activities."""

    cancellation_type: ActivityCancellationType = ActivityCancellationType.TRY_CANCEL
    """How the activity handles cancellation. For streaming, ``TRY_CANCEL``
    lets the run go on while the activity stops, so the ``error`` event it
    publishes can come after the workflow closes or among later events on
    ``streaming_topic``. ``WAIT_CANCELLATION_COMPLETED`` waits until the
    activity has published it. ``ABANDON`` sends no cancel, so the activity
    keeps publishing."""

    versioning_intent: VersioningIntent | None = None
    """Versioning intent for the activity."""

    summary_override: None | (str | ModelSummaryProvider) = None
    """Summary for the activity execution."""

    priority: Priority = Priority.default
    """Priority for the activity execution."""

    use_local_activity: bool = False
    """Whether to use a local activity. If changed during a workflow execution, that would break determinism."""

    streaming_topic: str | None = None
    """Stream topic to publish raw model stream events to when the workflow
    calls ``Runner.run_streamed``. Required for ``Runner.run_streamed``;
    if left as ``None``, ``run_streamed`` raises before scheduling any
    activity. The workflow must host a
    :class:`temporalio.contrib.workflow_streams.WorkflowStream` to receive
    the publishes; otherwise the signals are unhandled and dropped.

    Streaming is incompatible with ``use_local_activity`` (local activities
    do not support heartbeats or the workflow stream signal channel).

    .. warning::
        Streaming support is experimental and may change in future
        versions."""

    streaming_batch_interval: timedelta = timedelta(milliseconds=100)
    """Interval between automatic flushes for the stream publisher used
    by the streaming activity.

    .. warning::
        Streaming support is experimental and may change in future
        versions."""

    streaming_return_terminal_events_only: bool = False
    """When ``True``, ``invoke_model_activity_streaming`` still publishes every
    provider event to ``streaming_topic`` as it arrives, but returns only the
    terminal event(s) needed by the Agents SDK (plus
    ``response.output_item.done`` items when a completed response has an empty
    ``output``) as the activity result.

    Returning every raw delta event expands the activity result to roughly
    40 bytes per output character and can exceed Temporal's 2 MiB payload limit
    around 50 KB of output text. Enable this when workflows do not inspect
    intermediate ``RawResponsesStreamEvent`` deltas from
    ``RunResultStreaming.stream_events()``.

    .. warning::
        Streaming support is experimental and may change in future
        versions."""

    background_retrieval_timeout: timedelta | None = timedelta(minutes=30)
    """How long a model call in OpenAI's background mode waits for its
    response. It is the ``schedule_to_close_timeout`` of the activity that
    checks the response. When it expires, the plugin cancels the response and
    the model call fails. ``None`` waits without limit.

    .. warning::
        Background mode support is experimental and may change in future
        versions."""

    background_retrieval_retry_policy: RetryPolicy | None = field(
        default_factory=lambda: RetryPolicy(maximum_interval=timedelta(minutes=2))
    )
    """When a model call in OpenAI's background mode checks its response
    again. Each check is an attempt of the activity that checks the response,
    so ``maximum_attempts`` counts checks. By default the first check comes
    at once, the next after 1 second, and the wait doubles up to 2 minutes.
    ``None`` uses Temporal's default policy, whose wait doubles up to 100
    seconds.

    .. warning::
        Background mode support is experimental and may change in future
        versions."""
