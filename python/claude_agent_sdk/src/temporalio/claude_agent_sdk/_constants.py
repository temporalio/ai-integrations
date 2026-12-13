"""Constants shared across the Claude Agent SDK integration."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from typing import Final

from claude_agent_sdk import CLINotFoundError

from temporalio import workflow
from temporalio.common import RetryPolicy

STDIN_LABELS: Final[Mapping[str, str]] = {
    "user": "prompt",
    "control_request": "request",
    "control_response": "reply",
}

CONNECT: Final = "claude-agent-sdk-connect"
WRITE: Final = "claude-agent-sdk-write"
END_INPUT: Final = "claude-agent-sdk-end-input"
READ: Final = "claude-agent-sdk-read"
CLOSE: Final = "claude-agent-sdk-close"
RESERVE_PRIVATE_TASK_QUEUE: Final = "claude-agent-sdk-reserve-private-task-queue"

MAX_WORKER_CONNECT_ATTEMPTS: Final = 3
"""How many times ``TemporalTransport.connect()`` tries to start Claude Code, 30 seconds apart."""

MAX_RECONNECTS_PER_TURN: Final = 3
"""How many times ``TemporalClaudeSDKClient`` reconnects within one turn before the failure reaches the caller."""

DEFAULT_MAX_CONNECTIONS: Final = 10
"""The most Claude Code connections one private Worker Entity runs at once, unless the plugin
sets it."""

# Default options for each Activity, which the user's activity options override.

RESERVE_PRIVATE_TASK_QUEUE_OPTIONS: Final[workflow.ActivityConfig] = {
    "summary": "Reserve Claude Code connection",
    "start_to_close_timeout": timedelta(seconds=10),
    "schedule_to_start_timeout": timedelta(seconds=30),
    "retry_policy": RetryPolicy(maximum_attempts=1),
}

CONNECT_OPTIONS: Final[workflow.ActivityConfig] = {
    "summary": "Start Claude Code",
    "heartbeat_timeout": timedelta(seconds=10),
    "start_to_close_timeout": timedelta(minutes=5),
    "schedule_to_start_timeout": timedelta(seconds=10),
    "retry_policy": RetryPolicy(
        maximum_attempts=3, non_retryable_error_types=[CLINotFoundError.__name__]
    ),
}

WRITE_OPTIONS: Final[workflow.ActivityConfig] = {
    "start_to_close_timeout": timedelta(minutes=5),
    "heartbeat_timeout": timedelta(seconds=10),
    "schedule_to_start_timeout": timedelta(seconds=10),
    "retry_policy": RetryPolicy(maximum_attempts=3),
}

READ_OPTIONS: Final[workflow.ActivityConfig] = {
    "summary": "Read output",
    "heartbeat_timeout": timedelta(seconds=10),
    "start_to_close_timeout": timedelta(hours=8),
    "schedule_to_start_timeout": timedelta(seconds=10),
    "retry_policy": RetryPolicy(maximum_attempts=1),
}

END_INPUT_OPTIONS: Final[workflow.ActivityConfig] = {
    "summary": "End input",
    "heartbeat_timeout": timedelta(seconds=10),
    "start_to_close_timeout": timedelta(minutes=5),
    "schedule_to_start_timeout": timedelta(seconds=10),
    "retry_policy": RetryPolicy(maximum_attempts=3),
}

CLOSE_OPTIONS: Final[workflow.ActivityConfig] = {
    "summary": "Close Claude Code",
    "heartbeat_timeout": timedelta(seconds=10),
    "start_to_close_timeout": timedelta(minutes=5),
    "schedule_to_start_timeout": timedelta(seconds=10),
    "retry_policy": RetryPolicy(maximum_attempts=3),
}
