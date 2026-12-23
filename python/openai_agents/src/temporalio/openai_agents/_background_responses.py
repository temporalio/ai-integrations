"""Model calls in OpenAI's background mode, run as Activities that submit and retrieve the response.

With ``background=True`` in ``ModelSettings.extra_args`` or ``extra_body``, OpenAI answers the
request with the response's ID before the response finishes, and the Agents SDK would take that
answer for the model's reply. Instead, one Activity submits the request and returns the ID, which
Temporal records in the Workflow History, so a Worker that stops costs no new response. Another
Activity checks the response once per attempt until it finishes.

This module holds what the model stub in the Workflow and the Activities share.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from datetime import timedelta
from typing import Any, cast

from agents import ModelBehaviorError, ModelSettings
from openai import AsyncOpenAI, omit
from openai.resources.responses import AsyncResponses
from openai.types.responses import Response

from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

BACKGROUND_RESPONSES_PATCH = "temporalio.openai_agents.background-responses"
"""Patch ID that gates running a background model call as separate Activities.

Runs recorded without it ran such a call as one model Activity, which returned the unfinished
response, and keep doing so.
"""

RUNNING_ERROR_TYPE = "OpenAIBackgroundResponseRunning"
"""The ``ApplicationError`` type of a check that finds the response still running."""

CANCELLED_ERROR_TYPE = "OpenAIBackgroundResponseCancelled"
"""The ``ApplicationError`` type of a check that finds the response cancelled by someone else."""

ENDED_ERROR_TYPES = (ModelBehaviorError.__name__, CANCELLED_ERROR_TYPE)
"""The ``ApplicationError`` types of a check that finds the response ended without an answer.

The Agents SDK raises a ``failed`` or ``incomplete`` response as ``ModelBehaviorError``, with or
without background mode.
"""

# Codes of a failed response whose input OpenAI refuses. Without background mode, OpenAI answers
# such a request with an HTTP 400, which isn't retried. In background mode it accepts the request
# and fails the response later.
_REFUSED_CODES = ("context_length_exceeded", "invalid_prompt")


def requests_background(settings: ModelSettings) -> bool:
    """Whether the model settings ask for OpenAI's background mode."""
    return any(
        isinstance(options, Mapping)
        and cast(Mapping[str, Any], options).get("background") is True
        for options in (settings.extra_args, settings.extra_body)
    )


def retrieval_retry_policy(policy: RetryPolicy | None) -> RetryPolicy:
    """Retrieval's retry policy, which doesn't check a response again once it has ended.

    The model stub decides instead whether to submit a new response.
    """
    policy = policy or RetryPolicy()
    return dataclasses.replace(
        policy,
        non_retryable_error_types=[
            *(policy.non_retryable_error_types or ()),
            *ENDED_ERROR_TYPES,
        ],
    )


def retry_delay(
    policy: RetryPolicy | None,
    attempt: int,
    error: ApplicationError,
    time_left: timedelta | None = None,
) -> timedelta | None:
    """How long Temporal would wait to retry an Activity whose ``attempt``-th attempt raised ``error``.

    ``None`` if Temporal wouldn't retry it. Follows the server's rules for a retry policy and
    its defaults, and for a ``schedule_to_close_timeout`` that passes in ``time_left``: no
    retry starts after it.
    """
    policy = policy or RetryPolicy()
    if (
        error.non_retryable
        or error.type in (policy.non_retryable_error_types or ())
        or 0 < policy.maximum_attempts <= attempt
    ):
        return None
    longest = policy.maximum_interval or policy.initial_interval * 100
    try:
        delay = min(
            policy.initial_interval * policy.backoff_coefficient ** (attempt - 1),
            longest,
        )
    except OverflowError:
        delay = longest
    return None if time_left is not None and delay > time_left else delay


def refused_code(response: Response) -> str | None:
    """The code of a failed response whose input OpenAI refuses, if it is one."""
    if response.error is None:
        return None
    # The openai package's type doesn't list context_length_exceeded.
    code = cast(str, response.error.code)
    return code if code in _REFUSED_CODES else None


class ReadingClient:
    """An OpenAI client whose ``responses.create`` reads a background response that has ended.

    The Agents SDK builds the model's reply in ``get_response()`` from what ``create`` returns.
    Reading the response there, with the ``include``, ``extra_headers`` and ``extra_query`` that
    the SDK built for the request, lets the SDK build the reply, or raise for a failed response,
    as it does without background mode. Everything else goes to the wrapped client.
    """

    def __init__(self, client: AsyncOpenAI, response_id: str) -> None:
        """Wrap ``client`` to read the response ``response_id``."""
        self._client = client
        self.responses = _ReadingResponses(client.responses, response_id)

    def __getattr__(self, name: str) -> Any:
        """Return the wrapped client's attribute."""
        return getattr(self._client, name)


class _ReadingResponses:
    """``client.responses``, with ``create`` reading the response.

    Nothing else is forwarded, so no other path reaches the real ``create``, which starts a
    new response.
    """

    def __init__(self, responses: AsyncResponses, response_id: str) -> None:
        self._responses = responses
        self._response_id = response_id

    async def create(self, **kwargs: Any) -> Response:
        return await self._responses.retrieve(
            self._response_id,
            include=kwargs.get("include") or omit,
            extra_headers=kwargs.get("extra_headers"),
            extra_query=kwargs.get("extra_query"),
        )
