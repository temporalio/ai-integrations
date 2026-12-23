"""Worker-side tools for the terminal failure middleware tests.

Import this module before starting workers and pass it through the workflow
sandbox. The wrapped tool must already be in the process-local registry when
an activity worker receives its first invocation.
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import activity
from temporalio.common import RetryPolicy
from temporalio.deepagents import tool_as_activity
from temporalio.exceptions import ApplicationError


@activity.defn
async def rejected_search(query: str) -> str:
    """Search a source that rejects the query for good (non-retryable)."""
    raise ApplicationError(
        f"source rejected {query!r}", type="SourceRejected", non_retryable=True
    )


@activity.defn
async def down_search(query: str) -> str:
    """Search a source that is down (retryable, never recovers)."""
    raise RuntimeError(f"search backend down for {query!r}")


FAST_RETRY = RetryPolicy(
    initial_interval=timedelta(milliseconds=20),
    maximum_interval=timedelta(milliseconds=20),
    maximum_attempts=2,
)

REJECTED_TOOL = tool_as_activity(
    rejected_search,
    start_to_close_timeout=timedelta(seconds=20),
    activity_options={"retry_policy": None},
)
DOWN_TOOL = tool_as_activity(
    down_search,
    start_to_close_timeout=timedelta(seconds=20),
    activity_options={"retry_policy": FAST_RETRY},
)
