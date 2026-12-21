import type { Model, ModelProvider, ModelRequest, ModelResponse, StreamEvent } from '@openai/agents-core';
import type { ExecutionContext } from 'ava';
import { WorkflowFailedError, type WorkflowHandle } from '@temporalio/client';
import { ApplicationFailure, CancelledFailure } from '@temporalio/common';
import { temporal } from '@temporalio/proto';
import { helpers, type BaseContext } from '@temporalio/test-helpers';
import { MCP_UNSUPPORTED_OPTION_TYPE, OpenAIAgentsPlugin } from '..';
import {
  nexusMcpAbortSignal,
  nexusMcpAbortWorkflow,
  nexusMcpAgentWorkflow,
  nexusMcpCacheToggleWorkflow,
  nexusMcpDiscoveryCacheToggleWorkflow,
  nexusMcpCancelWorkflow,
  nexusMcpErrorResultsWorkflow,
  nexusMcpEventGroupsWorkflow,
  nexusMcpHooksWorkflow,
  nexusMcpSnapshotWorkflow,
  nexusMcpInvalidateWorkflow,
  nexusMcpRefusalWorkflow,
  type NexusMcpRefusal,
} from './workflows/openai-agents';
import {
  blockedWorkflowId,
  duplicateToolsHandler,
  changingToolsHandler,
  malformedToolHandler,
  nexusMcpWeatherHandler,
  reservedToolHandler,
} from './stubs/nexus-mcp';
import { textResponse, toolCallResponse } from './stubs/openai-agents';
import { makeOpenAIAgentsTestFunction, replay } from './helpers/openai-agents';

const test = makeOpenAIAgentsTestFunction();

/** Returns the scripted responses in order and keeps every request. */
class ScriptedModel implements Model {
  readonly requests: ModelRequest[] = [];
  constructor(private readonly responses: ModelResponse[]) {}

  async getResponse(request: ModelRequest): Promise<ModelResponse> {
    this.requests.push(request);
    const response = this.responses.shift();
    if (!response) throw new Error('no scripted response left');
    return response;
  }

  /** Returns the next scripted response as one `response_done` event. */
  async *getStreamedResponse(request: ModelRequest): AsyncIterable<StreamEvent> {
    const response = await this.getResponse(request);
    yield {
      type: 'response_done',
      response: {
        id: 'resp_scripted',
        usage: { requests: 1, inputTokens: 0, outputTokens: 0, totalTokens: 0 },
        output: response.output,
      },
    } as unknown as StreamEvent;
  }
}

class ScriptedModelProvider implements ModelProvider {
  constructor(readonly model: ScriptedModel) {}
  getModel(): Model {
    return this.model;
  }
}

/** Creates a Nexus endpoint that targets the test's task queue, and runs fn with a Worker. */
async function withNexusWorker<T>(
  t: ExecutionContext<BaseContext>,
  model: ScriptedModel | undefined,
  fn: (endpoint: string) => Promise<T>
): Promise<T> {
  const { createWorker, taskQueue } = helpers(t);
  const endpoint = `nexus-mcp-${taskQueue}`.replace(/[^A-Za-z0-9_-]/g, '-').slice(0, 200);
  const endpointId = await t.context.env.createNexusEndpoint(endpoint, taskQueue);
  try {
    const worker = await createWorker({
      plugins: [new OpenAIAgentsPlugin({ modelProvider: new ScriptedModelProvider(model ?? new ScriptedModel([])) })],
      nexusServices: [
        nexusMcpWeatherHandler,
        duplicateToolsHandler,
        reservedToolHandler,
        malformedToolHandler,
        changingToolsHandler,
      ],
    });
    return await worker.runUntil(() => fn(endpoint));
  } finally {
    await t.context.env.deleteNexusEndpoint(endpointId);
  }
}

type ScheduledAttributes = temporal.api.history.v1.INexusOperationScheduledEventAttributes;

async function scheduledOperations(handle: WorkflowHandle): Promise<ScheduledAttributes[]> {
  const history = await handle.fetchHistory();
  return (history.events ?? []).flatMap((event) =>
    event.nexusOperationScheduledEventAttributes ? [event.nexusOperationScheduledEventAttributes] : []
  );
}

function seconds(duration: { seconds?: unknown } | null | undefined): number {
  return Number(duration?.seconds ?? 0);
}

function toolNames(request: ModelRequest | undefined): string[] {
  return (request?.tools ?? []).map((tool) => (tool as { name: string }).name).sort();
}

function toolOutputs(request: ModelRequest | undefined): unknown[] {
  const input = Array.isArray(request?.input) ? request.input : [];
  return input.flatMap((item) => ('type' in item && item.type === 'function_call_result' ? [item.output] : []));
}

test('an agent lists and calls sync and async Nexus tools', async (t) => {
  const model = new ScriptedModel([
    toolCallResponse('get_weather', { city: 'Boston' }),
    toolCallResponse('long_forecast', { city: 'Boston' }),
    textResponse('Sunny now, rain next week.'),
  ]);
  await withNexusWorker(t, model, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpAgentWorkflow, {
      args: [{ endpoint, prompt: 'Weather in Boston?' }],
      // The server limits each operation timeout to the time left in the run, so the run timeout
      // must be longer than the defaults this test checks.
      workflowExecutionTimeout: '10 minutes',
    });
    t.is(await handle.result(), 'Sunny now, rain next week.');

    // list_tools lists only the operations marked as tools.
    t.deepEqual(toolNames(model.requests[0]), ['blocked_tool', 'fail_tool', 'get_weather', 'long_forecast']);
    const outputs = JSON.stringify(toolOutputs(model.requests[2]));
    t.regex(outputs, /Sunny in Boston/);
    t.regex(outputs, /Rain in Boston next week/);

    // The tool list is cached, so the three turns start one list_tools operation.
    const operations = await scheduledOperations(handle);
    t.deepEqual(
      operations.map((op) => op.operation),
      ['list_tools', 'get_weather', 'long_forecast']
    );
    for (const op of operations) {
      t.is(seconds(op.scheduleToCloseTimeout), 60, `${op.operation} gets the one-minute default`);
    }

    await replay(t, handle);
  });
});

test('a tool filter, structured content and Nexus operation options apply', async (t) => {
  const model = new ScriptedModel([toolCallResponse('get_weather', { city: 'Paris' }), textResponse('done')]);
  await withNexusWorker(t, model, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpAgentWorkflow, {
      args: [
        {
          endpoint,
          prompt: 'Weather in Paris?',
          allowedToolNames: ['get_weather'],
          useStructuredContent: true,
          nexusOperationOptions: { startToCloseTimeout: '2 minutes', scheduleToStartTimeout: '3 minutes', summary: 'weather' },
        },
      ],
      workflowExecutionTimeout: '10 minutes',
    });
    t.is(await handle.result(), 'done');

    t.deepEqual(toolNames(model.requests[0]), ['get_weather']);
    // The model gets the structured content as JSON, not the pretty-printed text content.
    t.deepEqual(toolOutputs(model.requests[1]), [{ type: 'text', text: '{"forecast":"Sunny in Paris"}' }]);

    // The filter applies to every listing. The tool list is still listed once.
    const operations = await scheduledOperations(handle);
    t.deepEqual(
      operations.map((op) => op.operation),
      ['list_tools', 'get_weather']
    );
    // list_tools is synchronous, so it gets a schedule-to-close timeout even when the options set
    // only startToCloseTimeout. A tool call gets no default; the server limits it to the run.
    const [listTools, getWeather] = operations;
    t.is(seconds(listTools!.scheduleToCloseTimeout), 60);
    t.true(seconds(getWeather!.scheduleToCloseTimeout) > 60);
    t.is(seconds(getWeather!.startToCloseTimeout), 120);
    t.is(seconds(getWeather!.scheduleToStartTimeout), 180);
    // The server limits scheduleToStartTimeout to the operation's scheduleToCloseTimeout.
    t.is(seconds(listTools!.scheduleToStartTimeout), 60);
  });
});

test('a callable tool filter gets the agent and the server name', async (t) => {
  const model = new ScriptedModel([textResponse('done')]);
  await withNexusWorker(t, model, async (endpoint) => {
    const { executeWorkflow } = helpers(t);
    await executeWorkflow(nexusMcpAgentWorkflow, {
      args: [{ endpoint, prompt: 'Hi', blockedByCallable: 'fail_tool' }],
      workflowExecutionTimeout: '60 seconds',
    });
    t.deepEqual(toolNames(model.requests[0]), ['blocked_tool', 'get_weather', 'long_forecast']);
  });
});

test('a zero timeout counts as unset', async (t) => {
  const model = new ScriptedModel([toolCallResponse('get_weather', { city: 'Rome' }), textResponse('done')]);
  await withNexusWorker(t, model, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpAgentWorkflow, {
      args: [{ endpoint, prompt: 'Weather in Rome?', nexusOperationOptions: { scheduleToCloseTimeout: 0, startToCloseTimeout: '0 seconds' } }],
      workflowExecutionTimeout: '10 minutes',
    });
    await handle.result();
    const operations = await scheduledOperations(handle);
    t.deepEqual(
      operations.map((op) => op.operation),
      ['list_tools', 'get_weather']
    );
    for (const op of operations) {
      t.is(seconds(op.scheduleToCloseTimeout), 60, `${op.operation} gets the one-minute default`);
    }
  });
});

test('invalidateToolsCache and close make the agent list tools again', async (t) => {
  for (const [between, listings] of [
    ['nothing', 1],
    ['invalidate', 2],
    ['close', 2],
  ] as const) {
    const model = new ScriptedModel([textResponse('one'), textResponse('two')]);
    await withNexusWorker(t, model, async (endpoint) => {
      const { startWorkflow } = helpers(t);
      const handle = await startWorkflow(nexusMcpInvalidateWorkflow, {
        args: [endpoint, between],
        workflowExecutionTimeout: '60 seconds',
      });
      await handle.result();
      const listTools = (await scheduledOperations(handle)).filter((op) => op.operation === 'list_tools');
      t.is(listTools.length, listings, between);
    });
  }
});

test('a failed operation and an unknown operation return error results', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { executeWorkflow } = helpers(t);
    const result = await executeWorkflow(nexusMcpErrorResultsWorkflow, {
      args: [endpoint],
      workflowExecutionTimeout: '60 seconds',
    });
    t.true(result.failedIsError);
    t.regex(String(result.failedText), /the weather service is down/);
    t.true(result.missingIsError);
    // The default name includes the endpoint, so servers on two endpoints get separate tool caches.
    t.is(result.defaultName, `nexus: ${endpoint}/nexusMcpWeather`);
  });
});

const refusals: [NexusMcpRefusal, string][] = [
  ['unknownOption', MCP_UNSUPPORTED_OPTION_TYPE],
  ['emptyEndpoint', MCP_UNSUPPORTED_OPTION_TYPE],
  ['emptyToolName', 'MCPError'],
  ['listToolsName', 'MCPError'],
  ['reservedToolListed', 'MCPError'],
  ['nullTimeout', MCP_UNSUPPORTED_OPTION_TYPE],
  ['nullSummary', MCP_UNSUPPORTED_OPTION_TYPE],
  ['nullCancellationType', MCP_UNSUPPORTED_OPTION_TYPE],
  ['nullEventGroups', MCP_UNSUPPORTED_OPTION_TYPE],
  ['meta', MCP_UNSUPPORTED_OPTION_TYPE],
  ['toolMetaResolver', MCP_UNSUPPORTED_OPTION_TYPE],
  ['toolMetaResolverOption', MCP_UNSUPPORTED_OPTION_TYPE],
  ['negativeTimeout', MCP_UNSUPPORTED_OPTION_TYPE],
  ['badDuration', MCP_UNSUPPORTED_OPTION_TYPE],
  ['badSummary', MCP_UNSUPPORTED_OPTION_TYPE],
  ['badCancellationType', MCP_UNSUPPORTED_OPTION_TYPE],
  ['badEventGroups', MCP_UNSUPPORTED_OPTION_TYPE],
  ['badEventGroupEntry', MCP_UNSUPPORTED_OPTION_TYPE],
  ['optionsNotObject', MCP_UNSUPPORTED_OPTION_TYPE],
  ['optionsFalse', MCP_UNSUPPORTED_OPTION_TYPE],
  ['lookalikeMarker', MCP_UNSUPPORTED_OPTION_TYPE],
  ['optionsNull', MCP_UNSUPPORTED_OPTION_TYPE],
  ['unprintableTimeout', MCP_UNSUPPORTED_OPTION_TYPE],
  ['staleListing', 'MCPError'],
  ['malformedTool', 'MCPError'],
  // NexusMCPClient fails a tool list with a duplicate name with no failure type of its own.
  ['invalidToolList', 'Error'],
];

test('invalid options and requests fail the workflow with a non-retryable failure', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { executeWorkflow } = helpers(t);
    for (const [refusal, type] of refusals) {
      const err = await t.throwsAsync(
        executeWorkflow(nexusMcpRefusalWorkflow, { args: [endpoint, refusal], workflowExecutionTimeout: '10 seconds' }),
        { instanceOf: WorkflowFailedError },
        refusal
      );
      // An agent run wraps the failure that ended it.
      let failure: unknown = err?.cause;
      while (failure instanceof ApplicationFailure && failure.type === 'AgentsWorkflowError') failure = failure.cause;
      t.true(failure instanceof ApplicationFailure, `${refusal}: ${String(err?.cause)}`);
      if (!(failure instanceof ApplicationFailure)) continue;
      t.is(failure.type, type, refusal);
      t.true(failure.nonRetryable, refusal);
    }
  });
});

test('errorFunction, tool guardrails and customDataExtractor apply', async (t) => {
  const model = new ScriptedModel([
    toolCallResponse('long_forecast', { city: 'Oslo' }),
    toolCallResponse('get_weather', { city: 'Oslo' }),
    textResponse('done'),
  ]);
  await withNexusWorker(t, model, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpHooksWorkflow, { args: [endpoint], workflowExecutionTimeout: '60 seconds' });
    const { customData, errorFunction } = await handle.result();

    t.true(errorFunction);
    t.deepEqual(toolOutputs(model.requests[1]).slice(-1), [{ type: 'text', text: 'long_forecast is blocked' }]);
    t.deepEqual(toolOutputs(model.requests[2]).slice(-1), [{ type: 'text', text: 'output redacted' }]);
    // The input guardrail rejects long_forecast before it runs.
    t.deepEqual(
      (await scheduledOperations(handle)).map((op) => op.operation),
      ['list_tools', 'get_weather']
    );
    t.deepEqual(customData.at(-1), { toolName: 'get_weather', structuredContent: { forecast: 'Sunny in Oslo' } });
  });
});

test('a change to cacheToolsList applies to the next listing', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpCacheToggleWorkflow, { args: [endpoint], workflowExecutionTimeout: '30 seconds' });
    // The service returns a new tool name on each listing.
    const [first, second, third, fourth] = await handle.result();
    t.is(new Set([first, second, third]).size, 3);
    // With caching on again, the server returns the latest list, as a native server does.
    t.is(fourth, third);
    t.is((await scheduledOperations(handle)).length, 3);
  });
});

test('agent discovery serves the agent SDK cache after caching is turned on again', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpDiscoveryCacheToggleWorkflow, {
      args: [endpoint],
      workflowExecutionTimeout: '30 seconds',
    });
    const [first, second, third, fourth] = await handle.result();
    t.not(second, first);
    // The agent SDK keeps the first listing in its own cache, as it does for a native server.
    t.is(third, first);
    // invalidateToolsCache() clears both caches, so the next discovery lists again.
    t.false([first, second].includes(fourth));
    t.is((await scheduledOperations(handle)).length, 3);
  });
});

test('listTools returns a copy of the cached tool list', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpSnapshotWorkflow, { args: [endpoint], workflowExecutionTimeout: '30 seconds' });
    const result = await handle.result();
    t.deepEqual(result.names, ['blocked_tool', 'fail_tool', 'get_weather', 'long_forecast']);
    t.deepEqual(Object.keys(result.schema as object), ['city']);
    // The second and third listings come from the cache.
    t.is((await scheduledOperations(handle)).length, 1);
  });
});

test('the server keeps its own copy of the event group list', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { executeWorkflow } = helpers(t);
    const toolCount = await executeWorkflow(nexusMcpEventGroupsWorkflow, {
      args: [endpoint],
      workflowExecutionTimeout: '30 seconds',
    });
    t.is(toolCount, 4);
  });
});

test('cancelling the workflow cancels the Nexus operation', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpCancelWorkflow, {
      args: [endpoint],
      workflowExecutionTimeout: '60 seconds',
    });
    let requestId: string | undefined;
    await waitFor(async () => {
      requestId = (await scheduledOperations(handle))[0]?.requestId ?? undefined;
      return requestId !== undefined;
    });
    const blocked = t.context.env.client.workflow.getHandle(blockedWorkflowId(requestId!));
    await waitFor(async () => (await statusOf(blocked)) === 'RUNNING');

    await handle.cancel();
    const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
    t.true(err?.cause instanceof CancelledFailure, String(err?.cause));
    // The backing Workflow gets the cancellation request.
    await waitFor(async () => (await statusOf(blocked)) === 'CANCELLED');
    t.pass();
  });
});

for (const stream of [false, true]) {
  test(`cancelling an agent run waits until the Nexus operation is cancelled (stream: ${stream})`, async (t) => {
    const model = new ScriptedModel([toolCallResponse('blocked_tool', {}), textResponse('unreachable')]);
    await withNexusWorker(t, model, async (endpoint) => {
      const { startWorkflow } = helpers(t);
      const handle = await startWorkflow(nexusMcpAgentWorkflow, {
        args: [
        { endpoint, prompt: 'Block', stream, nexusOperationOptions: { cancellationType: 'WAIT_CANCELLATION_COMPLETED' } },
      ],
        workflowExecutionTimeout: '60 seconds',
      });
      let requestId: string | undefined;
      await waitFor(async () => {
        requestId = (await scheduledOperations(handle)).find((op) => op.operation === 'blocked_tool')?.requestId ?? undefined;
        return requestId !== undefined;
      });
      const blocked = t.context.env.client.workflow.getHandle(blockedWorkflowId(requestId!));
      await waitFor(async () => (await statusOf(blocked)) === 'RUNNING');

      await handle.cancel();
      const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
      t.true(err?.cause instanceof CancelledFailure, String(err?.cause));
      // With WAIT_CANCELLATION_COMPLETED, the run ends only after the operation is cancelled.
      const types = ((await handle.fetchHistory()).events ?? []).map((event) => event.eventType);
      const EventType = temporal.api.enums.v1.EventType;
      const operationCancelled = types.indexOf(EventType.EVENT_TYPE_NEXUS_OPERATION_CANCELED);
      t.true(operationCancelled >= 0, 'the operation is cancelled');
      t.true(operationCancelled < types.indexOf(EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED));
    });
  });
}

/** Returns the Workflow's status, or undefined before the Workflow exists. */
test('aborting a tool call cancels the Nexus operation', async (t) => {
  await withNexusWorker(t, undefined, async (endpoint) => {
    const { startWorkflow } = helpers(t);
    const handle = await startWorkflow(nexusMcpAbortWorkflow, { args: [endpoint], workflowExecutionTimeout: '60 seconds' });
    let requestId: string | undefined;
    await waitFor(async () => {
      requestId = (await scheduledOperations(handle))[0]?.requestId ?? undefined;
      return requestId !== undefined;
    });
    const blocked = t.context.env.client.workflow.getHandle(blockedWorkflowId(requestId!));
    // Abort only after the operation started, so the abort cancels a running backing Workflow.
    await waitFor(async () => (await statusOf(blocked)) === 'RUNNING');
    await handle.signal(nexusMcpAbortSignal);
    t.deepEqual(await handle.result(), { preAbortedRethrowsReason: true, abortedRethrowsReason: true });

    // The pre-aborted call starts no operation, so the only operation is the aborted blocked_tool.
    const operations = await scheduledOperations(handle);
    t.deepEqual(
      operations.map((op) => op.operation),
      ['blocked_tool']
    );
    await waitFor(async () => (await statusOf(blocked)) === 'CANCELLED');
  });
});

async function statusOf(handle: WorkflowHandle): Promise<string | undefined> {
  try {
    return (await handle.describe()).status.name;
  } catch {
    return undefined;
  }
}

async function waitFor(check: () => boolean | Promise<boolean>, timeoutMs = 20_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!(await check())) {
    if (Date.now() > deadline) throw new Error('timed out waiting for condition');
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}
