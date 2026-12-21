# Locus

> Release stage: Pre-release.

This Temporal [Plugin](https://docs.temporal.io/develop/plugins-guide) runs [Locus](https://locusagents.ai/) agents inside Temporal Workflows. The agent's loop runs in the Workflow; every model call and every tool you register with `activity_as_tool` runs as a Temporal Activity, so it is retried by Temporal, recorded in Event History, and not repeated when a Worker restarts.

Published as [`temporalio-locus`](https://pypi.org/project/temporalio-locus/) and imported as `temporalio.locus`.

## Install

```bash
uv add temporalio-locus
```

Add the Locus extra for your model provider, for example `locus-sdk[oci]` for OCI Generative AI, and `temporalio-locus[mcp]` to use MCP servers.

## Quickstart

```python
import asyncio
from datetime import timedelta

from locus.agent import Agent
from locus.models import get_model

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.locus import LocusPlugin, TemporalModel, activity_as_tool
from temporalio.worker import Worker


@activity.defn
async def lookup_order(order_id: str) -> str:
    """Return the current status of an order."""
    return f"order {order_id}: shipped"


@workflow.defn
class SupportWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel("default", start_to_close_timeout=timedelta(seconds=60)),
            tools=[
                activity_as_tool(lookup_order, start_to_close_timeout=timedelta(seconds=30))
            ],
            system_prompt="Answer support questions using the order lookup.",
        )
        result = await agent.arun(prompt)
        return result.message or ""


async def main() -> None:
    plugin = LocusPlugin(models={"default": lambda: get_model("oci:openai.gpt-5.5")})
    client = await Client.connect("localhost:7233", plugins=[plugin])
    async with Worker(
        client,
        task_queue="locus",
        workflows=[SupportWorkflow],
        activities=[lookup_order],
    ):
        print(
            await client.execute_workflow(
                SupportWorkflow.run,
                "What happened to order ORD-7842?",
                id="support-1",
                task_queue="locus",
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
```

Build the `Agent` and its `TemporalModel` in Workflow code. Build the real model in a `LocusPlugin` factory: it runs on the Worker, so credentials never enter Event History.

## What runs where

| Locus | In a Workflow | Runs as |
| --- | --- | --- |
| Model call | `Agent(model=TemporalModel(name, ...))` | `locus_model_complete` Activity |
| Streamed model call | `agent.run(prompt, stream_tokens=True)` | `locus_model_stream` Activity; the Workflow gets the chunks when the call ends, and subscribers get them live with `streaming_topic` |
| Tool that does I/O | `activity_as_tool(fn, ...)` | the Activity `fn` |
| MCP server's tools | `Agent(mcp_servers=[TemporalMCPClient(name, ...)])` | `temporalio.mcp.{name}.list-tools` and `temporalio.mcp.{name}.call-tool` Activities, or Nexus operations for a `NexusService` |
| `@tool` function, sync or async | passed to `Agent(tools=[...])` | Workflow code; must be deterministic |

## Tool results

An Activity used with `activity_as_tool` can return what a Locus `@tool` returns. The tool's parameters come from the Activity's signature, resolved in the module that defines it. A result is decoded as the Activity's declared return type, so a dataclass or Pydantic model reaches Locus as that object and is formatted as Locus formats it. A `ToolOutput` keeps its `is_error`, `structured_content` and `content_blocks`: one flagged `is_error` is recorded as a failed tool call, as Locus does for its own tools.

The plugin's payload converter, `LocusPayloadConverter`, is what keeps those fields. The plugin installs it over the SDK's default and Pydantic converters. If you set your own payload converter class, the plugin leaves it in place; build it on `LocusPayloadConverter`, or a `ToolOutput` reaches the Workflow as its text alone. The same happens when the Activity runs on a Worker without the plugin.

## Models

`LocusPlugin(models=...)` maps a name to a factory returning a Locus model. A factory is called on first use and the model is kept for the Worker's lifetime. `TemporalModel(name, ...)` selects the factory and carries the Activity options of that agent's model calls. `TemporalModel` needs `start_to_close_timeout` or `schedule_to_close_timeout`. `heartbeat_timeout` defaults to 10 seconds, and the model Activities heartbeat at half of it.

## Retries

Temporal retries a failed model call with the Activity's `retry_policy`. An error Locus classifies as final (authentication, billing, a malformed request, a context overflow) fails the Activity without a retry, with type `Locus.<reason>`. Temporal is the only retry of a model call: Locus's own model retry (`model_retry`) does not apply to a `TemporalModel`, whatever its settings, so a call that Temporal has failed for good is not started again.

A failed tool Activity is handed to the model as a tool error, as Locus does for any tool that raises.

## Cancellation

Cancelling the Workflow cancels a running model call: the heartbeat delivers the cancel to the Activity, and the model's `complete` or `stream` is cancelled on the Worker. This needs a `heartbeat_timeout`, which `TemporalModel` sets by default.

## MCP

An MCP server's tools run as Activities. Register a factory for each server on the Worker, and refer to it by name in Workflow code with `TemporalMCPClient`. This needs the `mcp` extra, `temporalio-locus[mcp]`, which brings [`temporalio-mcp`](https://github.com/temporalio/ai-integrations/tree/main/python/mcp) and MCP Python SDK v2.

```python
# worker
from mcp import Client, StdioServerParameters, stdio_client

plugin = LocusPlugin(
    models={"default": lambda: get_model("oci:openai.gpt-5.5")},
    mcp_clients={
        "orders": lambda: Client(
            stdio_client(StdioServerParameters(command="orders-mcp-server"))
        )
    },
)

# workflow, inside the workflow method
orders = TemporalMCPClient("orders", start_to_close_timeout=timedelta(seconds=30))
agent = Agent(model=TemporalModel("default", ...), mcp_servers=[orders])
```

- The factory returns an `mcp.Client`, not Locus's `MCPClient`: the connection lives on the Worker, so its transport and credentials never enter Event History. Locus's own `MCPClient` connects from where it is built and is not supported in Workflow code.
- Listing the server's tools is the `temporalio.mcp.{name}.list-tools` Activity, and each tool call is a `temporalio.mcp.{name}.call-tool` Activity whose summary is the tool's name. The listing runs once per `TemporalMCPClient`; with `mcp_servers` that is on the agent's first run.
- `await orders.load_tools()` returns the tools as Locus tools, to pass in `Agent(tools=[...])` beside your own.
- `prefix="shop"` names the tools `shop_{name}` for the model; `allowed_tools=[...]` keeps only the named tools.
- A tool the server reports as failed is a tool error for the model, and its Activity succeeds. An Activity that fails, such as one whose server is down, is retried with `retry_policy`; by default without limit.
- Text, `structuredContent`, images and other content blocks reach Locus as they do from its `MCPClient`.
- Per-run headers (`headers_provider`), progress notifications and tool filters that are functions are not carried.

### Nexus-backed MCP servers

For tools on a Nexus-backed MCP server, register a `NexusService` instead of a factory. It needs `temporalio-mcp[nexus]`, which requires `temporalio>=1.38.0`. The workflow keeps the same `TemporalMCPClient("orders")` call, without Activity options:

```python
from temporalio.mcp import NexusService

plugin = LocusPlugin(
    models={"default": lambda: get_model("oci:openai.gpt-5.5")},
    mcp_clients={"orders": NexusService(service="Orders", endpoint="orders-endpoint")},
)
```

- Listing the tools and each tool call are Nexus operations that the Workflow starts. No MCP Activities run. A tool call's operation summary is `summary` from `TemporalMCPClient`, else the `summary` in the registration's `nexus_operation_config`, else the tool's name.
- Set operation options, such as timeouts and the cancellation type, with `nexus_operation_config` on the `NexusService`. Build the client inside the workflow method for a Nexus-registered name. There, an Activity option on `TemporalMCPClient` raises a non-retryable `ApplicationError` of type `MCPUnsupportedOption`, so the run fails before any operation starts. A client built outside workflow code, such as at module level, with an Activity option fails in `load_tools` instead, and Locus skips it like any failing server.
- Locus skips a server whose tool listing fails and logs a warning, for every MCP server. That includes an invalid tool list and a listed tool named `list_tools`.
- A failed operation is a tool error for the model, as a tool the server reports as failed is.
- Cancelling the Workflow cancels a running tool operation. With the default `WAIT_COMPLETED` cancellation type, the Workflow closes after the operation is cancelled.
- An endpoint that does not exist fails every Workflow Task, so the Workflow makes no progress until the endpoint exists or the run times out.
- The service's `list_tools` operation must return every tool in one response; `nextCursor` is ignored.

See [Nexus-backed tools](https://github.com/temporalio/ai-integrations/tree/main/python/mcp#nexus-backed-tools) in the `temporalio-mcp` README for the service shape, the supported options and how to move an existing name to Nexus.

## Multi-agent shapes

Locus's shapes run in Workflow code as they are. Give every agent a `TemporalModel`; each agent's model calls are then Activities, and the shape's own control flow replays with the Workflow.

```python
pipeline = SequentialPipeline(agents=[researcher, writer])
result = await pipeline.run("Summarise the incident.")
```

Tested: `SequentialPipeline`, `ParallelPipeline` (its agents' model Activities run concurrently), `StateGraph` with agent nodes, `Orchestrator` with specialists, `Swarm` and a `Handoff` chain.

## Streaming

The Workflow receives a streamed call's chunks together, when the model Activity returns, so that replay sees the same chunks. To show them to a user while the model is still answering, pass `streaming_topic` to `TemporalModel` and host a [`WorkflowStream`](https://docs.temporal.io/workflow-streams) on the Workflow. The model Activity then also publishes each `ModelChunkEvent` on that topic as the model produces it, batched on `streaming_batch_interval` (default 100 ms), and clients subscribe with `WorkflowStreamClient`.

```python
# workflow
@workflow.defn
class ChatWorkflow:
    def __init__(self) -> None:
        self.stream = WorkflowStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel(
                "default",
                start_to_close_timeout=timedelta(seconds=60),
                streaming_topic="tokens",
            )
        )
        text = ""
        async for event in agent.run(prompt, stream_tokens=True):
            if isinstance(event, ModelChunkEvent) and event.content:
                text += event.content
        return text

# client
stream = WorkflowStreamClient.create(client, workflow_id)
async for item in stream.subscribe(["tokens"], result_type=ModelChunkEvent):
    print(item.data.content or "", end="", flush=True)
```

- Locus streams a model call only in a streamed run, `agent.run(prompt, stream_tokens=True)`. `agent.arun(...)` makes unstreamed calls and publishes nothing.
- Without a `WorkflowStream` on the Workflow, published chunks are dropped and the run is unaffected.
- Publishing is a side effect of an Activity attempt: a failed attempt may leave chunks on the topic before the retry publishes its own.
- Workflow Streams is at an experimental release stage in the Python SDK.

### With a final-answer verifier

A run with `final_answer_verifier` and `hold_final_answer_tokens=True` keeps each answer back until the verifier accepts it. The model Activity publishes chunks before that, so `streaming_topic` cannot be used in such a run: it fails with `LocusHeldAnswerOnLiveStream` before the model is called, and nothing is published. Leave `streaming_topic` unset and publish the chunks the run yields, which are only the ones Locus released, from the Workflow:

```python
@workflow.defn
class VerifiedChatWorkflow:
    def __init__(self) -> None:
        self.stream = WorkflowStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = Agent(
            model=TemporalModel("default", start_to_close_timeout=timedelta(seconds=60)),
            final_answer_verifier=verifier,
            hold_final_answer_tokens=True,
        )
        tokens = self.stream.topic("tokens", type=ModelChunkEvent)
        text = ""
        async for event in agent.run(prompt, stream_tokens=True):
            if isinstance(event, ModelChunkEvent) and event.content:
                tokens.publish(event)
                text += event.content
        return text
```

Subscribers then see an answer once it is accepted, not while the model writes it.

## Waiting on a person

A Workflow can wait on a Signal or Update for as long as it takes, across Worker restarts. Locus's own pauses fit that: the run stops, the Workflow waits, and the answer resumes the run.

`ask_user`, which an agent has with `completion_mode="explicit"`, ends the run with an `InterruptEvent`. Wait for the answer and pass it to `agent.resume`:

```python
events = agent.run(prompt)
while True:
    question = None
    async for event in events:
        if isinstance(event, InterruptEvent):
            question = event.question
    if question is None:
        break
    self.question = question  # expose it with a Query
    await workflow.wait_condition(lambda: self.answer is not None)
    events = agent.resume(self.answer)
```

`interrupt()` in a `StateGraph` node returns a result with `interrupt` set. Resume with the paused state; no checkpointer is needed, because the Workflow holds it:

```python
paused = await graph.execute(state)
if paused.interrupt is not None:
    await workflow.wait_condition(lambda: self.answer is not None)
    result = await graph.execute(Command(resume=self.answer, update=paused.final_state))
```

`admit()` raises `AdmissionError` for an action that needs a person. Wait for the approver and call it again with `approved_by`; the side effect in `perform` can be an Activity. Give an `AuditTrail` the Workflow's clock, so a replayed run rebuilds the same hash chain:

```python
trail = AuditTrail(clock=lambda: workflow.now().isoformat())
try:
    await admit(action, perform, policy=policy, trail=trail)
except AdmissionError:
    await workflow.wait_condition(lambda: self.approver is not None)
    await admit(action, perform, policy=policy, trail=trail, approved_by=self.approver)
```

A tool that runs in the Workflow can also wait directly:

```python
@tool
async def refund_with_approval(order_id: str) -> str:
    """Refund an order once a person approves."""
    await workflow.wait_condition(lambda: self.approved is not None)
    ...
```

## Time, ids and randomness

Inside a Workflow, Locus's time budgets, `TimeLimit`, timestamps, run ids, tool-call ids and retry jitter use the Workflow's clock, `workflow.uuid4()` and `workflow.random()`, so a replayed run takes the same path. Activities and plain Locus code in the same process keep the real clock.

The plugin installs its sources through `locus.core.sources`, the one place Locus reads a clock, an id or a random number from, so this covers the loop, the multi-agent shapes and `StateGraph` alike. That module exists from Locus 6.8, which is why the plugin requires it.

## Not supported in Workflow code

- `agent.run_sync(...)`: it starts a thread. Use `await agent.arun(...)` or `agent.run(...)`.
- Checkpointers, memory managers, Locus's `MCPClient`, RAG stores and other Locus features that do their own I/O. Event History is the state store; call such features from an Activity. For MCP use `TemporalMCPClient`.
- A sandboxed tool (`@tool(sandbox=...)`). A sandbox starts a process, which Workflow code cannot do. The call is refused and the model receives a tool error that says so; call the tool from an Activity and register that Activity with `activity_as_tool`.
- `ExternalHooks`. It runs shell commands and HTTP calls at the agent's lifecycle points. The run fails with `LocusExternalHooks` before the model is called. Other hooks (`HookProvider`) run in the Workflow and must be deterministic like any Workflow code: no I/O, threads or wall-clock time.
- A model that keeps the conversation on the provider (`server_stateful`), such as `OCIResponsesModel` with its default `store="auto"`. Locus reads that flag from the `TemporalModel`, so it would never send the provider's continuation and each turn would start a new stored chain. The model call fails with `LocusStatefulModel`; build the model with `store=False`.
- An Activity with a `ctx` or `context` parameter, or one typed `ToolContext`, in `activity_as_tool`. Locus fills it with the run's live context, which cannot be sent to an Activity; `activity_as_tool` raises `ValueError`.
- Provider objects in a model's reply. `ModelResponse.logprobs` holds the provider SDK's own object on a direct model call; through `TemporalModel` it is the same data as a plain `dict`, so read `response.logprobs["content"]`, not `response.logprobs.content`.
- Model call options that are not JSON values: a callback, which cannot be sent, or a `date`, `bytes`, a tuple, a Pydantic model, `NaN` or an infinity, which would reach the model Activity as a string, a list, a dict or `null`. The run fails with `LocusUnserializableModelOption` before the model is called; pass JSON values, or set such an option on the model the factory builds.

## Payload size

A model Activity's input holds the whole conversation and its result holds the model's reply, so a long conversation or a large tool result can pass Temporal's payload size limit. An MCP server's tool list, and each MCP tool call's arguments and result, are recorded in Event History on both the Activity and the Nexus route, so they count toward the same limit.

## Develop

```bash
make sync   # install (non-editable) into .venv
make lint
make test
```

Repository conventions: [`AGENTS.md`](https://github.com/temporalio/ai-integrations/blob/main/AGENTS.md).
