# Temporal MCP integration

> Release stage: **Pre-release**.

`temporalio.mcp` lets native Temporal workflow code use MCP Python SDK
v2 clients. The workflow sees a durable proxy, while MCP transports, processes,
network connections, and credentials remain in worker-side Activities.

Version 0.2.0 changes both the import root and registered Activity-name prefix
from `temporalio.contrib.mcp` to `temporalio.mcp`. Workflows started with 0.1.x
must finish on 0.1.x workers before those workers are upgraded.

Install the integration with:

```bash
uv add temporalio-mcp
```

## Usage

Create the workflow-side client with a durable name and call the regular MCP
request/response operations:

```python
from mcp.types import TextContent
from temporalio import workflow
from temporalio.mcp import TemporalMCPClient


@workflow.defn
class WeatherWorkflow:
    @workflow.run
    async def run(self, city: str) -> str:
        mcp = TemporalMCPClient("weather")
        tools = await mcp.list_tools()
        assert any(tool.name == "get_weather" for tool in tools.tools)

        result = await mcp.call_tool("get_weather", {"city": city})
        content = result.content[0]
        assert isinstance(content, TextContent)
        return content.text
```

Register a worker-side factory under the same name. Streamable HTTP is the
simplest network transport:

```python
from mcp import Client
from temporalio.mcp import MCPPlugin
from temporalio.worker import Worker

plugin = MCPPlugin(
    {
        "weather": lambda: Client("https://example.com/mcp"),
    }
)

worker = Worker(
    temporal_client,
    task_queue="weather",
    workflows=[WeatherWorkflow],
    plugins=[plugin],
)
```

For a stdio server, return a fresh `Client` and transport from the factory:

```python
from mcp import Client, StdioServerParameters, stdio_client
from temporalio.mcp import MCPPlugin

parameters = StdioServerParameters(
    command="python",
    args=["weather_mcp_server.py"],
)
plugin = MCPPlugin(
    {
        "weather": lambda: Client(stdio_client(parameters)),
    }
)
```

`MCPPlugin` also accepts in-process MCP servers and custom MCP v2 transports
through the same `mcp.Client` API.

## Nexus-backed tools

To connect the MCP Client to a Nexus-backed MCP server, register a `NexusService` in the plugin to specify the service and endpoint to the Nexus service.

`NexusService` needs the `nexus` extra, which requires `temporalio>=1.38.0`:

```bash
uv add "temporalio-mcp[nexus]"
```

```python
from temporalio.mcp import MCPPlugin, NexusService

plugin = MCPPlugin(
    {
        "weather-nexus": NexusService(
            service="weather", endpoint="weather-endpoint"
        ),
    }
)
```

The workflow code can use `TemporalMCPClient("weather-nexus")`, and the plugin will make Nexus calls to the registered Nexus service called `weather` at `weather-endpoint`.

This plugin assumes that the Nexus service exposes a `list_tools` operation and one Nexus operation per tool.

The `list_tools` operation must return all tools in one response. The client reads only the `tools` of the result. It ignores `nextCursor`, so tools on later pages are missing. The `ListToolsResult` it returns has default values for `_meta`, `ttlMs` and `cacheScope`, not the values from the service.

To move an existing factory registration to Nexus, register the `NexusService` under a new name, and keep the old registration until the runs that use it finish. Do not change an existing name from a factory to a `NexusService`: in-flight runs replay with the registration of the current worker, so a replayed run schedules a Nexus operation where its history has an Activity, and replay fails.

The workflow change from the old name to the new name must also be replay-safe. A run that already called the old name replays the new workflow code, so the new name alone also schedules a Nexus operation where the history has an Activity. Gate the change with `workflow.patched()`:

```python
name = "weather-nexus" if workflow.patched("weather-nexus") else "weather"
mcp = TemporalMCPClient(name)
```

Worker Deployment Versioning is another way to keep in-flight runs on the old workflow code and registration.

### Nexus operation options

Set Nexus operation options with `nexus_operation_config`. Each level overrides the one before it, key by key:

1. `NexusService(..., nexus_operation_config=...)` sets the defaults for the registration.
2. `TemporalMCPClient(name, nexus_operation_config=...)` sets the options for the client.
3. `list_tools(nexus_operation_config=...)` and `call_tool(..., nexus_operation_config=...)` set the options for one call.

```python
from datetime import timedelta

plugin = MCPPlugin(
    {
        "weather-nexus": NexusService(
            service="weather",
            endpoint="weather-endpoint",
            nexus_operation_config={"schedule_to_close_timeout": timedelta(minutes=5)},
        ),
    }
)
```

- The keys are the Workflow Nexus operation options: timeouts, cancellation type, summary, and event groups.
- `NexusService` rejects `event_groups`, because `workflow.create_event_group()` needs a running workflow. Set event groups on the client or on a call.
- An unknown key fails the workflow with a non-retryable `ApplicationError` of type `MCPUnsupportedOption`. On `NexusService`, it raises `ValueError` when the plugin is built.
- If no level sets `schedule_to_close_timeout` or `start_to_close_timeout`, the operation gets a one-minute `schedule_to_close_timeout`.
- `list_tools` is a synchronous operation, and `start_to_close_timeout` does not apply to it. If no level sets `schedule_to_close_timeout`, `list_tools` gets a one-minute `schedule_to_close_timeout`.
- The server limits each timeout to the time left in the Workflow run.
- A cached tool list starts no operation, so `list_tools` options have no effect on it.
- A factory registration rejects `nexus_operation_config`.

To author a Nexus-backed MCP server, Temporal provides MCP authoring helpers in [`temporalio/temporalio-nexus-mcp`](https://github.com/temporalio/nexus-connector-mcp/tree/main/python) that automatically provides the `list_tools` operation and JSON schemas for Nexus operation handlers. This enables easy conversion of an existing Nexus service into an MCP server or authoring of a new Nexus-backed MCP server, without the need to manually write `list_tools` and generate JSON schemas.

Async long-running operations wait durably for completion and yield the worker during await, and workflow cancellation propagates to the Nexus operation.

## Operations and durability

For factory registrations, the proxy exposes these MCP operations, each backed
by a named Activity:

| Workflow method | Activity suffix | Result |
| --- | --- | --- |
| `list_tools()` | `list-tools` | `ListToolsResult` |
| `call_tool()` | `call-tool` | `CallToolResult` |
| `list_prompts()` | `list-prompts` | `ListPromptsResult` |
| `get_prompt()` | `get-prompt` | `GetPromptResult` |
| `list_resources()` | `list-resources` | `ListResourcesResult` |
| `list_resource_templates()` | `list-resource-templates` | `ListResourceTemplatesResult` |
| `read_resource()` | `read-resource` | `ReadResourceResult` |

List operations follow every server pagination cursor within one Activity and
return a complete result with `next_cursor=None`. `list_tools()` is cached per
`TemporalMCPClient` instance by default, so repeated calls on the same object
schedule no further Activities (a new instance starts with an empty cache). Set
`cache_tools_list=False` to schedule an Activity for every call. Every Activity
asks the server directly; the MCP client's own response cache is bypassed
because workflow history is the durable record. For a multi-page result,
response metadata is merged in page order, the shortest `ttl_ms` is retained,
and `cache_scope` is `private` when any page is private.

All operations default to a one-minute start-to-close timeout per Activity
attempt. Override this with an `ActivityConfig`; the default is added only when
both `start_to_close_timeout` and `schedule_to_close_timeout` are omitted or
`None`:

```python
from datetime import timedelta
from temporalio.mcp import TemporalMCPClient

mcp = TemporalMCPClient(
    "weather",
    activity_config={"start_to_close_timeout": timedelta(seconds=20)},
)
```

Activities have at-least-once execution semantics. An MCP tool can therefore
run more than once when a worker loses its completion response. Tools with side
effects should be idempotent, usually by accepting a stable idempotency key.

MCP operations heartbeat at half the `heartbeat_timeout` while they run, and
`heartbeat_timeout` defaults to 10 seconds. A cancel reaches a request already
running on a worker only through a heartbeat, and the heartbeat timeout is how
Temporal notices a lost worker before the start-to-close timeout. In Temporal
Cloud each heartbeat that reaches the service is an Action: with the default, at
most one every 8 seconds of a running request. Set `heartbeat_timeout` to `None`
or `timedelta(0)` in `activity_config` to turn heartbeats off. Configure the MCP
`Client`'s `read_timeout_seconds` when the request itself must be bounded.

## Errors and retries

A tool that fails returns a normal `CallToolResult` with `is_error=True`; the
workflow decides what to do with it. A JSON-RPC error response (an unknown
tool, prompt or resource, invalid arguments, a server-side failure) fails the
Activity with an `ApplicationError` of type `MCPProtocolError` whose
`details[0]` is the JSON-RPC error code. When the response includes JSON-RPC
error data, `details[1]` preserves it. Schema-invalid server responses use the
same error type, include Pydantic validation errors in `details[0]`, and are
non-retryable. So is a result the MCP client rejects: a tool result that doesn't
match the tool's output schema, or a call that runs past its input round limit.
Errors a retry cannot fix (parse and invalid-request errors,
unknown methods, invalid params, protocol-version, header and capability
mismatches, and URL elicitation) are also non-retryable.

Internal server errors, closed connections, request timeouts and transport
exceptions stay retryable. So does a lost session: when a server on an older MCP
protocol answers HTTP 404 for a session it no longer knows (for example after a
restart), the attempt fails with an invalid-request error (`Session terminated`
from the MCP client, or `Session not found` from an MCP Python SDK server), and
the retry opens a new connection and session. The default start-to-close
timeout limits each attempt, not the complete series of retries; with
Temporal's default retry policy and no schedule-to-close timeout, retryable
failures can retry indefinitely. Set `schedule_to_close_timeout` to bound the
total time including retries, and/or set a `retry_policy` to bound the number of
attempts:

```python
from datetime import timedelta
from temporalio.common import RetryPolicy
from temporalio.mcp import TemporalMCPClient

mcp = TemporalMCPClient(
    "weather",
    activity_config={
        "start_to_close_timeout": timedelta(seconds=20),
        "schedule_to_close_timeout": timedelta(minutes=1),
        "retry_policy": RetryPolicy(maximum_attempts=3),
    },
)
```

Most JSON-RPC error responses leave the shared worker connection in place. A
closed connection, request timeout or unsupported negotiated protocol version
makes the worker reconnect before the next operation.

## Connections and configuration

Parameterless factories reuse modern, sessionless MCP connections until they
have been idle for five minutes. Set `connection_idle_timeout=None` to retain
them until plugin shutdown, or `timedelta(0)` to close them whenever they become
idle. Connections using a legacy MCP handshake are not shared between
Activities.

A factory may instead declare one positional parameter. The matching workflow
client passes `factory_argument` to it:

```python
plugin = MCPPlugin(
    {
        "weather": lambda tenant: Client(endpoint_for(tenant)),
    }
)

mcp = TemporalMCPClient("weather", factory_argument="acme")
```

A non-`None` argument creates a fresh client for every Activity. It is recorded
in workflow history, so use only a stable, non-secret identifier. Resolve URLs,
tokens, and other secrets inside the worker-side factory.

Connection reuse is an optimization, not durable session storage. A process
restart creates a new connection, while completed MCP results remain in
workflow history and replay without reconnecting.
