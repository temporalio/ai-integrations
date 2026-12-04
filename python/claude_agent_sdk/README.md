# Claude Agent SDK Temporal Integration

> Release stage: [Pre-release](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk).

Run Claude Code agents from Temporal Workflows with the
[Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview). `TemporalTransport` carries
Claude Code's input and output through Activities, so approvals, hooks, and custom tools run in the
Workflow and survive Worker restarts.

## Install

```bash
uv add temporalio-claude-agent-sdk
```

## Usage

Use the Claude Agent SDK in the Workflow as usual, and pass it a `TemporalTransport` with the same
options as the client:

```python
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage
from temporalio import workflow
from temporalio.claude_agent_sdk import TemporalTransport


@workflow.defn
class ReviewWorkflow:
    @workflow.run
    async def run(self) -> str:
        options = ClaudeAgentOptions()
        transport = TemporalTransport(options)
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query("Review utils.py for bugs that would cause crashes.")
            async for message in client.receive_response():
                if isinstance(message, ResultMessage):
                    return message.result or ""
        return ""
```

Add `ClaudeAgentSDKPlugin` to the Worker:

```python
from temporalio.claude_agent_sdk import ClaudeAgentSDKPlugin
from temporalio.worker import Worker

worker = Worker(
    client,
    task_queue="agents",
    workflows=[ReviewWorkflow],
    plugins=[ClaudeAgentSDKPlugin()],
)
```

## Recover from losing Claude Code

`TemporalClaudeSDKClient` is a `ClaudeSDKClient` that survives losing Claude Code or its Worker.
It starts Claude Code again after the last finished turn and repeats the turn in progress:

```python
from temporalio.claude_agent_sdk import TemporalClaudeSDKClient

async with TemporalClaudeSDKClient(ClaudeAgentOptions()) as client:
    await client.query("Review utils.py for bugs that would cause crashes.")
    async for message in client.receive_response():
        ...
```

## Worker-side hooks

Claude Code's stderr goes to the connector on the Worker, not `ClaudeAgentOptions.stderr`:

```python
ClaudeAgentSDKPlugin(connector=SubprocessConnector(stderr=logger.info))
```

To act on each message from Claude Code on the Worker, such as publishing stream events to a
Workflow Stream, subclass `ConnectionHooks` and pass it as `connection_hooks`. Its `on_message`
gets each message with the context passed to `TemporalClaudeSDKClient.query(..., query_context=...)`.

## Documentation

The [Temporal documentation](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk)
covers:

- [Custom tools](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk#provide-custom-tools)
- [Hooks and human approval](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk#add-guardrails-to-agent-behavior)
- [Streaming output](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk#stream-output-from-a-workflow)
- [Running Claude Code outside the Worker](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk#configure-a-custom-connector)
- [Recovering from a lost Worker](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk#manage-the-worker-connection-to-claude-code)
- [Configuration and errors](https://docs.temporal.io/develop/python/integrations/claude-agent-sdk#reference-and-troubleshooting)

The [samples](https://github.com/temporalio/samples-python/tree/main/claude_agent_sdk_plugin) show
each of these end to end.
