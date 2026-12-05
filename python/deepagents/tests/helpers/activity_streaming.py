"""Worker-side tool fixture shared with the sandboxed Workflow test."""

import asyncio
from datetime import timedelta

from temporalio.deepagents import tool_as_activity

release_tool = asyncio.Event()
tool_finished = asyncio.Event()


async def uppercase(value: str) -> str:
    """Uppercase the model's answer."""
    await release_tool.wait()
    tool_finished.set()
    return value.upper()


uppercase_tool = tool_as_activity(
    uppercase, start_to_close_timeout=timedelta(seconds=15)
)
