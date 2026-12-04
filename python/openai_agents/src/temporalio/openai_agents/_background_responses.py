"""Model calls in OpenAI's background mode, continued by the model activity's retries.

With ``background=True`` in ``ModelSettings.extra_args`` or ``extra_body``, OpenAI runs a
response as a job and answers the request with the response's ID before it finishes. The
Agents SDK takes that first answer for the model's reply. The model activity instead
records the ID in its heartbeat details and polls the response until it finishes, so a
retried attempt continues the same response instead of paying for a new one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, cast

from agents import ModelSettings
from openai import AsyncOpenAI, NotFoundError
from openai.resources.responses import AsyncResponses
from openai.types.responses import Response

from temporalio import activity
from temporalio.api.enums.v1 import PendingActivityState
from temporalio.exceptions import ApplicationError

# Names the response in the heartbeat details. A retry on a newer Worker reads what an
# older one recorded, so keep it stable.
_DETAILS_KEY = "background_response_id"

# Statuses of a response that hasn't finished.
_RUNNING = ("queued", "in_progress")

# Seconds between reads of a running response: the first wait, then doubling up to
# the longest.
_FIRST_POLL = 1.0
_LONGEST_POLL = 5.0

# Seconds that cancelling a response, or asking the server whether a retry follows,
# may hold up the end of the attempt.
_CANCEL_TIMEOUT = 5.0
_DESCRIBE_TIMEOUT = 5.0


def requests_background(settings: ModelSettings) -> bool:
    """Whether the model settings ask for OpenAI's background mode."""
    return any(
        isinstance(options, Mapping)
        and cast(Mapping[str, Any], options).get("background") is True
        for options in (settings.extra_args, settings.extra_body)
    )


class BackgroundResponse:
    """The background response of one model activity attempt.

    ``client`` is the OpenAI client to give the Agents SDK. Its ``responses.create``
    continues the response that an earlier attempt recorded, or starts one, and returns
    it once it has finished. Every other request goes to the wrapped client unchanged.
    """

    def __init__(self, client: AsyncOpenAI) -> None:
        """Wrap ``client`` for one attempt."""
        self._responses = client.responses
        # The stand-in only forwards to the client, hence the cast.
        self.client = cast(
            AsyncOpenAI,
            cast(object, _Client(client, _Responses(client.responses, self))),
        )
        # The response this attempt continues or has started.
        self._response_id = _recorded_response_id()

    def heartbeat_details(self) -> tuple[Any, ...]:
        """The heartbeat details that name the response for the next attempt."""
        if self._response_id is None:
            return ()
        return ({_DETAILS_KEY: self._response_id},)

    async def create(self, **kwargs: Any) -> Response:
        """Continue the recorded response, or start one, and wait until it finishes."""
        # Reads and cancels go where the create went, such as through a gateway that
        # checks a header, and a read returns fields such as encrypted reasoning only
        # if it asks for them too.
        options = {
            key: kwargs[key]
            for key in ("extra_headers", "extra_query")
            if key in kwargs
        }
        reads = (
            {**options, "include": kwargs["include"]}
            if kwargs.get("include")
            else options
        )
        try:
            response = await self._continue(reads)
            if response is None:
                # An attempt that ends during this request never learns the ID, as
                # when the Worker crashes then, so the response runs unread.
                response = cast(Response, await self._responses.create(**kwargs))
            self._response_id = response.id
            if not activity.info().is_local:
                # Now, rather than at the next timer heartbeat, which never comes
                # without a heartbeat timeout. A local activity can't heartbeat.
                activity.heartbeat(*self.heartbeat_details())
            delay = _FIRST_POLL
            while response.status in _RUNNING:
                await asyncio.sleep(delay)
                delay = min(delay * 2, _LONGEST_POLL)
                response = await self._retrieve(response.id, reads)
        except BaseException:
            if self._response_id is not None and await _no_attempt_continues(
                self._response_id
            ):
                await self._cancel(self._response_id, options)
            raise
        if response.status == "cancelled":
            # Not by this attempt. The Agents SDK would take the unfinished response
            # for the model's reply.
            raise ApplicationError(
                f"OpenAI background response {response.id} was cancelled before it "
                "finished",
                type="OpenAIBackgroundResponseCancelled",
            )
        # Completed, or failed or incomplete, which the Agents SDK raises as it does
        # without background mode.
        return response

    async def _continue(self, reads: dict[str, Any]) -> Response | None:
        """The recorded response, if it's still running or has completed."""
        if self._response_id is None:
            return None
        try:
            response = await self._retrieve(self._response_id, reads)
        except NotFoundError:
            # Deleted, or another project's.
            response = None
        if response is not None and (
            response.status in _RUNNING or response.status == "completed"
        ):
            return response
        # Failed, incomplete, cancelled or gone: start a new response, as a retry
        # without background mode does.
        self._response_id = None
        return None

    async def _retrieve(self, response_id: str, reads: dict[str, Any]) -> Response:
        return cast(Response, await self._responses.retrieve(response_id, **reads))

    async def _cancel(self, response_id: str, options: dict[str, Any]) -> None:
        try:
            await asyncio.wait_for(
                self._responses.cancel(response_id, **options), _CANCEL_TIMEOUT
            )
        except Exception:
            activity.logger.warning(
                "Could not cancel OpenAI background response %s; it may run to the end",
                response_id,
                exc_info=True,
            )


def _recorded_response_id() -> str | None:
    """The response that an earlier attempt of this activity recorded, if any."""
    details = activity.info().heartbeat_details
    recorded = details[0] if details else None
    if isinstance(recorded, Mapping):
        response_id = cast(Mapping[str, Any], recorded).get(_DETAILS_KEY)
        if isinstance(response_id, str):
            return response_id
    return None


async def _no_attempt_continues(response_id: str) -> bool:
    """Whether no later attempt will continue the response after this one ends.

    That is so when the workflow asked to cancel the activity, and for a local activity,
    which can't pass the ID on. It is also so when the server no longer knows the
    attempt and the workflow has closed or the activity has ended, as after a cancel
    under ``TRY_CANCEL`` or a timeout on the last attempt. Any other end, such as a
    Worker shutdown, a timeout that a retry follows or a pause, leaves the response for
    the attempt that follows.
    """
    if activity.info().is_local:
        return True
    details = activity.cancellation_details()
    if details is None:
        return False
    if details.cancel_requested:
        return True
    # Core reports a closed workflow, and an attempt that the server timed out, alike.
    return details.not_found and await _activity_ended(response_id)


async def _activity_ended(response_id: str) -> bool:
    """Whether the workflow has closed or no longer has the activity pending.

    Asks the server. If it can't be asked, the response is left running.
    """
    info = activity.info()
    if info.workflow_id is None:
        # Not run by a workflow.
        return False
    try:
        description = await asyncio.wait_for(
            activity.client()
            .get_workflow_handle(info.workflow_id, run_id=info.workflow_run_id)
            .describe(),
            _DESCRIBE_TIMEOUT,
        )
    except Exception:
        activity.logger.warning(
            "Could not describe the workflow to tell whether a retry continues OpenAI "
            "background response %s; it is left running",
            response_id,
            exc_info=True,
        )
        return False
    if description.close_time is not None:
        return True
    # A pending activity awaits or runs its retry, unless the workflow cancelled it.
    return not any(
        pending.activity_id == info.activity_id
        and pending.state
        != PendingActivityState.PENDING_ACTIVITY_STATE_CANCEL_REQUESTED
        for pending in description.raw_description.pending_activities
    )


class _Responses:
    """``client.responses``, with ``create`` going to the attempt's background response."""

    def __init__(self, responses: AsyncResponses, background: BackgroundResponse):
        self._responses = responses
        self._background = background

    def __getattr__(self, name: str) -> Any:
        return getattr(self._responses, name)

    async def create(self, **kwargs: Any) -> Response:
        return await self._background.create(**kwargs)


class _Client:
    """An OpenAI client with its ``responses`` replaced."""

    def __init__(self, client: AsyncOpenAI, responses: _Responses) -> None:
        self._client = client
        self.responses = responses

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
