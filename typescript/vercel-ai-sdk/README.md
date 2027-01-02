# Temporal Vercel AI SDK integration

Release stage: Generally Available.

Run Vercel AI SDK agents as durable Temporal Workflows. Model and MCP requests
execute as Activities so Temporal can record results, retry failures and replay
completed calls.

```typescript
// Worker setup
import { AiSdkPlugin } from '@temporalio/vercel-ai-sdk';
import { openai } from '@ai-sdk/openai';

const plugins = [new AiSdkPlugin({ modelProvider: openai })];
```

```typescript
// Workflow code
import { generateText } from 'ai';
import { temporalProvider } from '@temporalio/vercel-ai-sdk/workflow';

export async function answer(prompt: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt,
  });
  return result.text;
}
```

Register `plugins` with the Temporal Worker. Provider credentials belong in the
Worker environment. See the [integration guide](https://docs.temporal.io/develop/typescript/integrations/ai-sdk)
for model, tool, streaming and MCP configuration. That guide currently uses the
SDK-owned `@temporalio/ai-sdk` name; this repository owns the new
`@temporalio/vercel-ai-sdk` coordinate.

Provider errors follow the AI SDK's own retry verdict. An `APICallError` with
`isRetryable: false`, for example a 400 or 401 response, fails the model
Activity with a non-retryable `ApplicationFailure`, and Temporal does not retry
it. The same applies to such an error in a streamed `error` part. The failure
type does not change. It is `APICallError` for a thrown error and `Error` for a
streamed `error` part. The Workflow receives an `ActivityFailure` whose `cause`
is that `ApplicationFailure`. Other errors, such as a 408, 409, 429 or 5xx response or
a lost connection, are retried under the Activity's retry policy.

MCP client factories must resolve to a client with callable `tools()` and
`close()` methods. An invalid result now fails the Activity without retries with
type `MCPClientFactoryTypeError`. Fix these factories before upgrading: the next
attempt of an in-flight Activity also runs this check.

An MCP Activity fails without retries when the server answers with a JSON-RPC
parse error, invalid request, method not found or invalid params error, also on
`initialize`. The failure type is `MCPProtocolError`, `details` holds the error
code, and the error `data` of the server is not recorded. A lost session stays
retryable, because a retry opens a new one: an invalid request error that came
with HTTP 404, or with the message `Session not found` or `Session terminated`
and no `data`. Versions of `@ai-sdk/mcp` that do not report the HTTP status of
a JSON-RPC error are covered by the message only. The other errors were
retried before, with type `MCPClientError`. This is a breaking change for retry
policies and Workflow code that match on that type: update them before upgrading.
An Activity of an in-flight execution that is retrying one of these errors stops
at its next attempt on an upgraded Worker. Replay of recorded history does not
change.

File data given as a `Uint8Array` crosses the Activity boundary as a base64
string, because Temporal's JSON payload converter does not keep `Uint8Array`
values. This applies to prompt file parts and to files the model generates. A
provider receives `{ type: 'data', data: '<base64>' }` in place of the bytes, and
`result.files` gives the same bytes back through `uint8Array`.

This applies to model Activities that a Workflow schedules after the upgrade. The
commands a Workflow sends do not change, so an execution that is in flight replays
as before. An execution that sent or received `Uint8Array` file data before the
upgrade keeps the corrupted bytes in its Event History. To repair it, reset it to
the `WorkflowTaskCompleted` event immediately before the `ActivityTaskScheduled`
event of the affected model Activity, for example with
`temporal workflow reset --event-id <id>`. The Workflow then schedules that
Activity again, with the bytes intact. A restart of the Workflow has the same
effect. Other executions need no action.

Prompts can include image and file parts given as URLs. The Workflow does not
download them, because the Workflow sandbox has no network. The model Activity
passes each URL that the Worker's model lists in `supportedUrls` to the model
and downloads the others with `createDownload()` from `ai`, as `generateText`
does. That download refuses private and local addresses. To change it, pass a
`download` function to `AiSdkPlugin`. A downloaded image gets the media type
that its bytes show, as in `generateText`. Downloaded bytes are not recorded in
Event History, and an Activity retry downloads them again. For that reason a
model call that downloaded a file returns no `request.body`. An
`experimental_download` function given to `generateText` runs in the Workflow
and is told that the model supports every URL.

An execution that started on 1.x, in which an `experimental_download` function
scheduled an Activity for a URL, doesn't replay on this version.

The plugin registers Activities named `invokeModel`, `invokeModelStreaming` and
`invokeEmbeddingModel`, plus `<server>-listTools` and `<server>-callTool` for
each MCP server. A different Activity with one of these names fails with
`Duplicate registration of Activity '<name>'`. If it is registered before
`AiSdkPlugin` (in the Worker's `activities` or by an earlier plugin),
`Worker.create` fails. If a plugin applied after `AiSdkPlugin` replaces one,
`worker.run()` fails before the Worker polls. `Worker.create` applies the
Worker's `plugins` in order, then the `NativeConnection`'s.

To fix a collision with your own Activity or an MCP server name, rename one of
them. `StrandsPlugin` (`@temporalio/strands-agents`) also registers
`invokeModel` and `invokeModelStreaming`, and neither plugin can rename them, so
run the two integrations on separate Workers and task queues. Two `AiSdkPlugin`
instances count as the same only when they share the `modelProvider` object
and, for each MCP server name both register, the same factory function and idle
timeout. A provider or factory created separately for each instance is refused
even when its settings are equal, for example `createOpenAI({ apiKey })` called
once per plugin, or an `async () => ...` factory written inline in each options
object. To use models from more than one provider, give one `AiSdkPlugin` a
`modelProvider` that combines them, for example
`customProvider({ languageModels, fallbackProvider })` from `ai`.

## Nexus-backed MCP servers

`NexusMCPServer` gets MCP tools from a Nexus service and runs each tool call as
a Nexus operation from the Workflow. The Worker registers nothing for it.
Import it from `@temporalio/vercel-ai-sdk/nexus-mcp`, so Workflows that import
only `@temporalio/vercel-ai-sdk/workflow` do not bundle the MCP libraries.

```typescript
// Workflow code
import { generateText, isStepCount } from 'ai';
import { NexusMCPServer } from '@temporalio/vercel-ai-sdk/nexus-mcp';
import { temporalProvider } from '@temporalio/vercel-ai-sdk/workflow';

export async function forecast(prompt: string): Promise<string> {
  const server = new NexusMCPServer({ service: 'Weather', endpoint: 'weather-endpoint' });
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt,
    tools: await server.tools(),
    // Lets the model answer after a tool result.
    stopWhen: isStepCount(5),
  });
  return result.text;
}
```

The service needs a `list_tools` operation and one operation per tool. The
[`@temporalio/nexus-mcp`](https://github.com/temporalio/nexus-connector-mcp/tree/main/typescript)
helpers build both from a Nexus service handler. Create the Nexus endpoint
before Workflows use it. Without it, the Workflow Task fails and retries until
the run times out. `NexusMCPServer` needs `@ai-sdk/mcp` 2.0.105 or later.

- Workflow cancellation, or an aborted `abortSignal`, cancels the operation as
  its `cancellationType` defines. `generateText` and `streamText` turn the
  cancellation into a tool error, so the Workflow completes unless it checks
  `CancellationScope.current().consideredCancelled`.
- A failed operation returns a tool result with `isError` set, as the AI SDK
  MCP client does.
- `nexusOperationOptions` applies to every operation. Without a timeout, each
  operation gets a one-minute `scheduleToCloseTimeout`. `startToCloseTimeout`
  does not limit synchronous operations.
- Bad options and an invalid tool list fail the Workflow with a non-retryable
  `ApplicationFailure`.
- `list_tools` must return every tool in one response. The client ignores
  `nextCursor`. Results are not checked against `outputSchema`.
- Tool inputs and results are recorded in Event History, so the payload size
  limit applies to them.

Switching a Workflow between `TemporalMCPClient` and `NexusMCPServer` changes
the commands it schedules, so guard the change with `patched()` or let open
runs finish first.

## Heartbeats and streaming

The model and embedding Activities get a 10-second `heartbeatTimeout` unless you
set one in the provider options. They heartbeat every half of that timeout while
they run, so a lost Worker is noticed, and a cancellation request reaches the
Activity, within about that timeout. A call shorter than half the timeout sends no
heartbeat. Set `heartbeatTimeout: 0` to turn heartbeats off. Then a lost Worker
is noticed only at `startToCloseTimeout`, and a cancellation request does not
reach the Activity.

Workers on 1.0.0 don't heartbeat on a timer. While both versions run, a call
that this version schedules and a 1.0.0 Worker runs fails after 10 seconds
without a heartbeat, and so does each retry.

- To upgrade, deploy this version to the Workers that run the model Activities
  first. If the same Workers run Workflows too, deploy it with
  `heartbeatTimeout: 0` and remove that in a later deploy.
- To roll back, first deploy with `heartbeatTimeout: 0`, then wait for the
  calls scheduled before that deploy to finish: they keep the 10-second timeout.
- Runs pinned with Worker Versioning avoid both, when their model Activities
  use the Workflow's task queue.

When `invokeModelStreaming` is retried, the new attempt publishes all of its
stream parts to the topic again, after the parts the failed attempt published.
A subscriber that wants only the last attempt can discard what it has when a
`stream-start` part arrives. The `@ai-sdk/openai` models send `stream-start` as
the first part of every call, but the provider specification does not require
it, so a custom provider may not send it.

## Event History size

The model Activities leave the raw HTTP bodies out of their results, because
Event History records every result. The request body repeats the prompt that the
Activity input already holds, and the response body repeats the content. So
`request.body` and `response.body` are `undefined` in Workflow code. This holds
for `generateText` and `streamText` results even when `include.requestBody` or
`include.responseBody` is set, for `embed` and `embedMany` responses, and for
middleware that reads the model result. Response headers, `id`, `modelId` and
`timestamp` are kept.

By default `embedMany` sends all values to one `invokeEmbeddingModel` Activity,
and Temporal rejects a result over 2 MB (about 70 to 100 embeddings of 1536
dimensions). Set `maxEmbeddingsPerCall` in the `embeddingModel` options of
`TemporalProvider` to split the values into one Activity per chunk. Changing
this value in a deployed Workflow needs Workflow versioning, because it changes
the Activities the Workflow schedules.

The split applies to the values only. Each chunk gets the same `providerOptions`
as the full call. So do not set `maxEmbeddingsPerCall` together with provider
options that hold one entry for each value, such as
`providerOptions.google.content`. The provider refuses such a chunk, because the
counts do not match. For those calls, split the values in the Workflow and call
`embedMany` one time for each chunk, with the options of that chunk.

```typescript
const provider = new TemporalProvider({ embeddingModel: { maxEmbeddingsPerCall: 32 } });
```

## Abort signals and timeouts

An `abortSignal` passed to `generateText`, `streamText` or `embedMany` stays in
the Workflow. When it aborts, the plugin cancels the model Activity and the call
rejects with the signal's reason. An already aborted signal schedules no
Activity. The Activity passes its own cancellation signal to the model, but a
running Activity learns about cancellation only through heartbeats. The AI SDK
`timeout` option does not work in the Workflow sandbox. A number or `totalMs`
fails with `AbortSignal is not defined`, and `stepMs` fails with
`DOMException is not defined` when its timer fires. Use the Activity
`startToCloseTimeout` instead.

An execution that started on 1.x, in which a signal aborted while a model or
embedding call ran, doesn't replay on this version: on 1.x the abort sent no
command.

Development details are in [typescript/README.md](../README.md).
