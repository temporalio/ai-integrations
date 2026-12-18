import { randomUUID } from 'node:crypto';
import type {
  LanguageModelV4,
  LanguageModelV4GenerateResult,
  LanguageModelV4StreamResult,
  ProviderV4,
} from '@ai-sdk/provider';
import type { ExecutionContext } from 'ava';
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js';
import { WorkflowFailedError, type WorkflowHandle } from '@temporalio/client';
import { ApplicationFailure, CancelledFailure, defaultPayloadConverter } from '@temporalio/common';
import { temporal } from '@temporalio/proto';
import type { BaseContext } from '@temporalio/test-helpers';
import { helpers, waitUntil } from '@temporalio/test-helpers';
import { Worker as CoreWorker } from '@temporalio/worker';
import { AiSdkPlugin } from '..';
import type { NexusMCPServerOptions } from '../nexus-mcp';
import { makeAiSdkTestFunction } from './helpers/ai-sdk';
import { duplicateToolsHandler, imageToolsHandler, reservedToolsHandler, weatherHandler } from './helpers/nexus-mcp';
import type { ModelResponse } from './stubs/ai-sdk';
import {
  createFinishReason,
  createUsage,
  helloWorkflowGenerator,
  TestProvider,
  textResponse,
  toolCallResponse,
} from './stubs/ai-sdk';
import {
  nexusMcpAbortWorkflow,
  nexusMcpAgentWorkflow,
  nexusMcpCallWorkflow,
  nexusMcpEventGroupsWorkflow,
  nexusMcpGenerateTextCancelWorkflow,
  nexusMcpGetterOptionsWorkflow,
  nexusMcpImageWorkflow,
  nexusMcpLookalikeMarkerWorkflow,
  nexusMcpStreamTextCancelWorkflow,
  nexusMcpToolSchemasWorkflow,
} from './workflows/ai-sdk';

// The tests run one at a time. Each starts a Worker, and many Workers at once can push Workflow
// activations past the SDK's 5-second isolate limit on small CI runners.
const test = makeAiSdkTestFunction();

const EventType = temporal.api.enums.v1.EventType;

function plugin(responses: Generator<ModelResponse> = helloWorkflowGenerator(), modelProvider?: ProviderV4): AiSdkPlugin {
  return new AiSdkPlugin({ modelProvider: modelProvider ?? new TestProvider(responses) });
}

/** Streams one call to slowForecast that waits for a signal. */
class SlowForecastStreamProvider implements ProviderV4 {
  readonly specificationVersion = 'v4';

  languageModel(_modelId: string): LanguageModelV4 {
    return {
      specificationVersion: 'v4',
      provider: 'temporal-test',
      modelId: 'streaming-test-model',
      supportedUrls: {},
      async doGenerate(): Promise<LanguageModelV4GenerateResult> {
        throw new Error('Generate not supported.');
      },
      async doStream(): Promise<LanguageModelV4StreamResult> {
        return {
          stream: new ReadableStream({
            start(controller) {
              controller.enqueue({ type: 'stream-start', warnings: [] });
              controller.enqueue({
                type: 'tool-call',
                toolCallId: 'call-1',
                toolName: 'slowForecast',
                input: JSON.stringify({ city: 'Oslo', wait: true }),
              });
              controller.enqueue({ type: 'finish', finishReason: createFinishReason('tool-calls'), usage: createUsage() });
              controller.close();
            },
          }),
        };
      },
    };
  }

  embeddingModel(): never {
    throw new Error('Not implemented.');
  }

  imageModel(): never {
    throw new Error('Not implemented.');
  }
}

/**
 * Run fn with a Worker that serves the Weather Nexus service, and an endpoint that routes to
 * the Worker's task queue. The Worker also runs the caller Workflows.
 */
async function withNexusWorker(
  t: ExecutionContext<BaseContext>,
  fn: (server: NexusMCPServerOptions) => Promise<void>,
  options: {
    responses?: Generator<ModelResponse>;
    modelProvider?: ProviderV4;
    nexusOperationOptions?: NexusMCPServerOptions['nexusOperationOptions'];
  } = {}
): Promise<void> {
  const { createWorker, taskQueue } = helpers(t);
  const endpointName = `nexus-mcp-${randomUUID()}`;
  const endpoint = await t.context.env.createNexusEndpoint(endpointName, taskQueue);
  try {
    const worker = await createWorker({ plugins: [plugin(options.responses, options.modelProvider)], nexusServices: [weatherHandler, reservedToolsHandler, duplicateToolsHandler, imageToolsHandler] });
    await worker.runUntil(
      fn({ service: 'Weather', endpoint: endpointName, nexusOperationOptions: options.nexusOperationOptions })
    );
  } finally {
    await t.context.env.deleteNexusEndpoint(endpoint);
  }
}

type ScheduledEvent = temporal.api.history.v1.IHistoryEvent;

async function scheduledOperations(handle: WorkflowHandle): Promise<ScheduledEvent[]> {
  const history = await handle.fetchHistory();
  return (history.events ?? []).filter((event) => event.eventType === EventType.EVENT_TYPE_NEXUS_OPERATION_SCHEDULED);
}

function seconds(duration: { seconds?: unknown } | null | undefined): number | undefined {
  return duration?.seconds == null ? undefined : Number(duration.seconds);
}

function summary(event: ScheduledEvent): string | undefined {
  const payload = event.userMetadata?.summary;
  return payload ? defaultPayloadConverter.fromPayload<string>(payload) : undefined;
}

/**
 * Wait until the caller has started its asynchronous operation, and return the backing Workflow ID.
 * The handler names the backing Workflow after the operation's request ID.
 */
async function startedOperationWorkflowId(handle: WorkflowHandle): Promise<string> {
  let requestId: string | undefined;
  await waitUntil(async () => {
    const history = await handle.fetchHistory();
    const started = history.events?.some((event) => event.eventType === EventType.EVENT_TYPE_NEXUS_OPERATION_STARTED);
    const scheduled = history.events?.find(
      (event) => event.nexusOperationScheduledEventAttributes?.operation === 'slowForecast'
    );
    requestId = started ? (scheduled?.nexusOperationScheduledEventAttributes?.requestId ?? undefined) : undefined;
    return requestId !== undefined;
  }, 20_000);
  return `forecast-${requestId!}`;
}

async function assertCancelled(t: ExecutionContext<BaseContext>, workflowId: string): Promise<void> {
  await waitUntil(async () => {
    const description = await t.context.env.client.workflow.getHandle(workflowId).describe();
    return description.status.name === 'CANCELLED';
  }, 20_000);
  t.pass();
}

function* forecastGenerator(): Generator<ModelResponse> {
  yield toolCallResponse('getForecast', JSON.stringify({ city: 'Boston' }));
  yield textResponse('Sunny in Boston');
}

test.serial('Nexus MCP tools run in generateText and replay', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgentWorkflow, { args: [server, 'Weather in Boston?'] });
      const result = await handle.result();

      t.deepEqual(result.toolNames, ['binaryForecast', 'failForecast', 'getForecast', 'slowForecast']);
      t.is(result.text, 'Sunny in Boston');
      const output = result.toolOutputs[0] as CallToolResult;
      t.deepEqual(output.structuredContent, { city: 'Boston', forecast: 'sun' });
      t.falsy(output.isError);
      t.deepEqual(result.toolOutputChanges, []);

      await CoreWorker.runReplayHistory(
        { workflowBundle: t.context.workflowBundle, plugins: [plugin()] },
        await handle.fetchHistory()
      );
    },
    { responses: forecastGenerator() }
  );
});

test.serial('Nexus MCP tool schemas come from the tool list', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const tools = await executeWorkflow(nexusMcpToolSchemasWorkflow, { args: [server] });
    const getForecast = tools['getForecast']!;
    t.is(getForecast.description, 'Get the forecast for a city.');
    t.is(getForecast.type, 'dynamic');
    t.like(getForecast.jsonSchema, {
      type: 'object',
      properties: { city: { type: 'string' }, wait: { type: 'boolean' } },
      required: ['city'],
      additionalProperties: false,
    });
  });
});

test.serial('Nexus MCP asynchronous tool waits for its backing Workflow', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const result = (await executeWorkflow(nexusMcpCallWorkflow, {
      args: [server, 'slowForecast', { city: 'Oslo' }],
    })) as CallToolResult;
    t.deepEqual(result.structuredContent, { city: 'Oslo', forecast: 'snow' });
  });
});

test.serial('Nexus MCP tool failures return isError results', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const failed = (await executeWorkflow(nexusMcpCallWorkflow, {
      args: [server, 'failForecast', { city: 'Atlantis' }],
    })) as CallToolResult;
    t.true(failed.isError);
    t.deepEqual(failed.content, [{ type: 'text', text: 'unknown city' }]);

    const binary = (await executeWorkflow(nexusMcpCallWorkflow, {
      args: [server, 'binaryForecast', { city: 'Lima' }],
    })) as CallToolResult;
    t.true(binary.isError);
    t.regex((binary.content[0] as { text: string }).text, /binary data is not JSON/);
  });
});

test.serial('Nexus MCP default timeouts and summaries', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const handle = await startWorkflow(nexusMcpCallWorkflow, { args: [server, 'getForecast', { city: 'Rome' }] });
    await handle.result();
    const [listTools, call] = await scheduledOperations(handle);

    t.is(listTools!.nexusOperationScheduledEventAttributes?.operation, 'list_tools');
    t.is(seconds(listTools!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
    t.is(summary(listTools!), undefined);
    t.is(call!.nexusOperationScheduledEventAttributes?.operation, 'getForecast');
    t.is(seconds(call!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
    t.is(summary(call!), 'getForecast');
  });
});

test.serial('Nexus MCP list_tools keeps a deadline when only startToCloseTimeout is set', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpCallWorkflow, { args: [server, 'getForecast', { city: 'Rome' }] });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);

      t.is(seconds(listTools!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
      t.is(seconds(call!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), undefined);
      t.is(seconds(call!.nexusOperationScheduledEventAttributes?.startToCloseTimeout), 300);
    },
    { nexusOperationOptions: { startToCloseTimeout: '5 minutes' } }
  );
});

test.serial('Nexus MCP treats a zero timeout as unset', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpCallWorkflow, {
        args: [server, 'getForecast', { city: 'Rome' }],
        workflowExecutionTimeout: '10 minutes',
      });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);
      for (const event of [listTools!, call!]) {
        t.is(seconds(event.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
      }
    },
    { nexusOperationOptions: { scheduleToCloseTimeout: 0, startToCloseTimeout: '0 seconds' } }
  );
});

test.serial('Nexus MCP options apply to every operation', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpCallWorkflow, { args: [server, 'getForecast', { city: 'Rome' }] });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);

      for (const event of [listTools!, call!]) {
        t.is(seconds(event.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 120);
        t.is(seconds(event.nexusOperationScheduledEventAttributes?.scheduleToStartTimeout), 90);
        t.is(summary(event), 'weather');
      }
    },
    { nexusOperationOptions: { scheduleToCloseTimeout: '2 minutes', scheduleToStartTimeout: '90 seconds', summary: 'weather' } }
  );
});

for (const [title, overrides] of [
  ['an empty service', { service: '' }],
  ['an unknown Nexus operation option', { nexusOperationOptions: { bogus: 1 } }],
  ['a negative timeout', { nexusOperationOptions: { scheduleToCloseTimeout: -1000 } }],
  ['a timeout that is not a duration', { nexusOperationOptions: { startToCloseTimeout: 'soon' } }],
  ['a summary that is not a string', { nexusOperationOptions: { summary: 5 } }],
  ['an unknown cancellation type', { nexusOperationOptions: { cancellationType: 'NEVER' } }],
  ['event groups that are not an array', { nexusOperationOptions: { eventGroups: 'group' } }],
  ['an event group that is not a marker', { nexusOperationOptions: { eventGroups: ['group'] } }],
  ['a null timeout', { nexusOperationOptions: { scheduleToCloseTimeout: null } }],
  ['a null summary', { nexusOperationOptions: { summary: null } }],
  ['a null cancellation type', { nexusOperationOptions: { cancellationType: null } }],
  ['null event groups', { nexusOperationOptions: { eventGroups: null } }],
  ['options that are not an object', { nexusOperationOptions: [] }],
  ['options that are false', { nexusOperationOptions: false }],
  ['options that are null', { nexusOperationOptions: null }],
  ['a timeout that cannot be turned into a string', { nexusOperationOptions: { scheduleToCloseTimeout: { toString: null } } }],
] as const) {
  test.serial(`Nexus MCP fails the Workflow for ${title}`, async (t) => {
    const { executeWorkflow } = helpers(t);
    await withNexusWorker(t, async (server) => {
      const err = await t.throwsAsync(
        executeWorkflow(nexusMcpCallWorkflow, { args: [{ ...server, ...overrides }, 'getForecast', { city: 'Rome' }] }),
        { instanceOf: WorkflowFailedError }
      );
      t.true(err!.cause instanceof ApplicationFailure);
      t.is((err!.cause as ApplicationFailure).type, 'MCPUnsupportedOption');
      t.true((err!.cause as ApplicationFailure).nonRetryable);
    });
  });
}

test.serial('Nexus MCP reads service and endpoint getters of an options object', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const names = await executeWorkflow(nexusMcpGetterOptionsWorkflow, { args: [server] });
    t.true(names.includes('getForecast'), names.join(','));
  });
});

test.serial('Nexus MCP fails the Workflow for a reserved tool name', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const handle = await startWorkflow(nexusMcpCallWorkflow, {
      args: [{ ...server, service: 'ReservedTools' }, 'list_tools', {}],
    });
    const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
    t.true(err!.cause instanceof ApplicationFailure, String(err!.cause));
    t.is((err!.cause as ApplicationFailure).type, 'MCPError');
    t.true((err!.cause as ApplicationFailure).nonRetryable);
    t.regex(err!.cause!.message, /tool name "list_tools" is reserved/);
    // tools() refuses the list, so only list_tools was scheduled.
    t.is((await scheduledOperations(handle)).length, 1);
  });
});

test.serial('Nexus MCP keeps its own copy of the event group list', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const toolNames = await executeWorkflow(nexusMcpEventGroupsWorkflow, { args: [server] });
    t.deepEqual(toolNames, ['binaryForecast', 'failForecast', 'getForecast', 'slowForecast']);
  });
});

test.serial('Nexus MCP gives the model image results as file parts', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const result = await executeWorkflow(nexusMcpImageWorkflow, { args: [server] });
      t.deepEqual(result.modelOutputs, [
        { type: 'content', value: [{ type: 'file', mediaType: 'image/png', data: { type: 'data', data: 'aGVsbG8=' } }] },
      ]);
      t.is(result.title, 'Screenshot');
      t.like(result.metadata, { toolName: 'screenshot', title: 'Screenshot', annotations: { readOnlyHint: true } });
    },
    { responses: screenshotGenerator() }
  );
});

test.serial('Nexus MCP fails the Workflow for an event group lookalike', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const err = await t.throwsAsync(executeWorkflow(nexusMcpLookalikeMarkerWorkflow, { args: [server] }), {
      instanceOf: WorkflowFailedError,
    });
    t.true(err!.cause instanceof ApplicationFailure, String(err!.cause));
    t.is((err!.cause as ApplicationFailure).type, 'MCPUnsupportedOption');
    t.true((err!.cause as ApplicationFailure).nonRetryable);
  });
});

function* screenshotGenerator(): Generator<ModelResponse> {
  yield toolCallResponse('screenshot', '{}');
  yield textResponse('A screenshot');
}

test.serial('Nexus MCP fails the Workflow for an invalid tool list', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const err = await t.throwsAsync(
      executeWorkflow(nexusMcpCallWorkflow, { args: [{ ...server, service: 'DuplicateTools' }, 'getForecast', {}] }),
      { instanceOf: WorkflowFailedError }
    );
    t.true(err!.cause instanceof ApplicationFailure, String(err!.cause));
    t.true((err!.cause as ApplicationFailure).nonRetryable);
    t.regex(err!.cause!.message, /more than once/);
  });
});

test.serial('Nexus MCP Workflow cancellation cancels the operation', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const handle = await startWorkflow(nexusMcpCallWorkflow, {
      args: [server, 'slowForecast', { city: 'Oslo', wait: true }],
    });
    const backingWorkflowId = await startedOperationWorkflowId(handle);

    await handle.cancel();
    const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
    t.true(err!.cause instanceof CancelledFailure);
    await assertCancelled(t, backingWorkflowId);
    // The default cancellation type waits until the operation is cancelled before the run ends.
    const types = ((await handle.fetchHistory()).events ?? []).map((event) => event.eventType);
    const operationCancelled = types.indexOf(EventType.EVENT_TYPE_NEXUS_OPERATION_CANCELED);
    t.true(operationCancelled >= 0);
    t.true(operationCancelled < types.indexOf(EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED));
  });
});

test.serial('Nexus MCP abortSignal cancels the operation', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const handle = await startWorkflow(nexusMcpAbortWorkflow, {
      args: [server, 'slowForecast', { city: 'Oslo', wait: true }],
    });
    const backingWorkflowId = await startedOperationWorkflowId(handle);

    await handle.signal('abortRequest');
    t.is(await handle.result(), 'AbortError');
    await assertCancelled(t, backingWorkflowId);
  });
});

for (const call of ['generateText', 'streamText'] as const) {
  test.serial(`Nexus MCP Workflow cancellation during ${call} becomes a tool error`, async (t) => {
    const { startWorkflow } = helpers(t);
    await withNexusWorker(
      t,
      async (server) => {
        const workflow = call === 'generateText' ? nexusMcpGenerateTextCancelWorkflow : nexusMcpStreamTextCancelWorkflow;
        const handle = await startWorkflow(workflow, { args: [server] });
        const backingWorkflowId = await startedOperationWorkflowId(handle);

        await handle.cancel();
        // The call turns the cancellation into a tool-error part and ends after one step, so
        // the Workflow completes unless it checks for cancellation itself.
        const result = await handle.result();
        t.is(result.toolErrors.length, 1);
        t.true(result.consideredCancelled);
        await assertCancelled(t, backingWorkflowId);
        // The default cancellation type waits until the operation is cancelled before the run ends.
        const types = ((await handle.fetchHistory()).events ?? []).map((event) => event.eventType);
        const operationCancelled = types.indexOf(EventType.EVENT_TYPE_NEXUS_OPERATION_CANCELED);
        t.true(operationCancelled >= 0);
        t.true(operationCancelled < types.indexOf(EventType.EVENT_TYPE_WORKFLOW_EXECUTION_COMPLETED));
      },
      call === 'generateText' ? { responses: slowForecastGenerator() } : { modelProvider: new SlowForecastStreamProvider() }
    );
  });
}

function* slowForecastGenerator(): Generator<ModelResponse> {
  yield toolCallResponse('slowForecast', JSON.stringify({ city: 'Oslo', wait: true }));
}
