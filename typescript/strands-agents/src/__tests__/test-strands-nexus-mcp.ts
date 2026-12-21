import { randomUUID } from 'node:crypto';
import type { Message, ModelStreamEvent, StreamOptions } from '@strands-agents/sdk';
import type { ExecutionContext, TestFn } from 'ava';
import { WorkflowFailedError, type WorkflowHandle } from '@temporalio/client';
import { ApplicationFailure, CancelledFailure, defaultPayloadConverter } from '@temporalio/common';
import { temporal } from '@temporalio/proto';
import type { BaseContext } from '@temporalio/test-helpers';
import { test as anyTest, helpers, waitUntil } from '@temporalio/test-helpers';
import { Worker } from '@temporalio/worker';
import { StrandsPlugin } from '..';
import type { NexusMCPServerOptions } from '../nexus-mcp';
import { imageToolsHandler, invalidListHandlers, weatherHandler } from './helpers/nexus-mcp';
import { setupTestEnv, StubModel, textTurn, toolCallTurn } from './helpers/strands';
import { cancelAgent, nexusMcpAgent, nexusMcpListTools, sandboxBase64Probe } from './workflows/nexus-mcp';

const test = anyTest as TestFn<BaseContext>;

setupTestEnv(test, require.resolve('./workflows/nexus-mcp'));

const EventType = temporal.api.enums.v1.EventType;

function plugin(turns: ModelStreamEvent[][] = [textTurn('done')], model?: StubModel): StrandsPlugin {
  return new StrandsPlugin({ models: { test: () => model ?? new StubModel(turns) } });
}

/** Records the image bytes of each tool result that the model activity gets. */
class ImageRecordingModel extends StubModel {
  readonly images: string[] = [];

  override async *stream(messages: Message[], options?: StreamOptions): AsyncIterable<ModelStreamEvent> {
    for (const block of messages.flatMap((message) => message.content)) {
      if (block.type !== 'toolResultBlock') continue;
      for (const item of block.content) {
        if (item.type === 'imageBlock' && item.source.type === 'imageSourceBytes') {
          this.images.push(Buffer.from(item.source.bytes).toString());
        }
      }
    }
    yield* super.stream(messages, options);
  }
}

/**
 * Run fn with a Worker that serves the Nexus MCP services, and an endpoint that routes to the
 * Worker's task queue. The Worker also runs the caller Workflows.
 */
async function withNexusWorker(
  t: ExecutionContext<BaseContext>,
  fn: (server: NexusMCPServerOptions) => Promise<void>,
  options: {
    turns?: ModelStreamEvent[][];
    model?: StubModel;
    nexusOperationOptions?: NexusMCPServerOptions['nexusOperationOptions'];
  } = {}
): Promise<void> {
  const { createWorker, taskQueue } = helpers(t);
  const endpointName = `nexus-mcp-${randomUUID()}`;
  const endpoint = await t.context.env.createNexusEndpoint(endpointName, taskQueue);
  try {
    const worker = await createWorker({
      plugins: [plugin(options.turns, options.model)],
      nexusServices: [weatherHandler, imageToolsHandler, ...invalidListHandlers],
    });
    const server: NexusMCPServerOptions = { service: 'Weather', endpoint: endpointName };
    if (options.nexusOperationOptions !== undefined) server.nexusOperationOptions = options.nexusOperationOptions;
    await worker.runUntil(fn(server));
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

const forecastTurns = (): ModelStreamEvent[][] => [
  toolCallTurn('getForecast', 'call_1', { city: 'Boston' }),
  toolCallTurn('failForecast', 'call_2', { city: 'Atlantis' }),
  textTurn('Sunny in Boston'),
];

test.serial('an agent runs Nexus MCP tools and replays', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [server, 'Weather in Boston?'] });
      const result = await handle.result();

      t.is(result.reply, 'Sunny in Boston');
      t.deepEqual(result.toolNames, ['failForecast', 'getForecast', 'slowForecast']);
      t.like(result.toolSpecs['getForecast'], {
        name: 'getForecast',
        description: 'Get the forecast for a city.',
        inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
        outputSchema: { type: 'object', properties: { forecast: { type: 'string' } } },
      });
      t.deepEqual(result.toolResults, [
        {
          status: 'success',
          blocks: [{ type: 'textBlock', text: JSON.stringify({ city: 'Boston', forecast: 'sun' }, null, 2) }],
        },
        // A failed operation is an error result. The model gets it as tool output.
        { status: 'error', blocks: [{ type: 'textBlock', text: 'unknown city' }] },
      ]);

      await Worker.runReplayHistory(
        { workflowBundle: t.context.workflowBundle, plugins: [plugin()] },
        await handle.fetchHistory()
      );
    },
    { turns: forecastTurns() }
  );
});

test.serial('a Nexus MCP tool backed by a Workflow returns its result', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const result = await executeWorkflow(nexusMcpAgent, { args: [server, 'Forecast for Oslo?'] });
      t.deepEqual(result.toolResults, [
        {
          status: 'success',
          blocks: [{ type: 'textBlock', text: JSON.stringify({ city: 'Oslo', forecast: 'snow' }, null, 2) }],
        },
      ]);
    },
    { turns: [toolCallTurn('slowForecast', 'call_1', { city: 'Oslo' }), textTurn('Snow')] }
  );
});

test.serial('Strands maps a Nexus MCP image result to an image block for the model', async (t) => {
  const { executeWorkflow } = helpers(t);
  const model = new ImageRecordingModel([toolCallTurn('screenshot', 'call_1', {}), textTurn('A screenshot')]);
  await withNexusWorker(
    t,
    async (server) => {
      const result = await executeWorkflow(nexusMcpAgent, { args: [{ ...server, service: 'ImageTools' }, 'Screenshot'] });
      t.deepEqual(result.toolResults, [{ status: 'success', blocks: [{ type: 'imageBlock', format: 'png' }] }]);
      t.like(result.toolSpecs['screenshot'], { annotations: { readOnlyHint: true } });
      // The tool returned base64 'aGVsbG8='. The model activity gets the decoded bytes.
      t.deepEqual(model.images, ['hello']);
      // A Workflow of the same bundle on the same Worker that constructs no NexusMCPServer does not
      // get the plugin's atob and btoa.
      const probe = await executeWorkflow(sandboxBase64Probe);
      t.not(probe.atob, 'decodeBase64');
      t.not(probe.btoa, 'encodeBase64');
    },
    { model }
  );
});

test.serial('Nexus MCP default timeouts and summaries', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [server, 'Weather in Rome?'] });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);

      t.is(listTools!.nexusOperationScheduledEventAttributes?.operation, 'list_tools');
      t.is(seconds(listTools!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
      t.is(summary(listTools!), undefined);
      t.is(call!.nexusOperationScheduledEventAttributes?.operation, 'getForecast');
      t.is(seconds(call!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
      t.is(summary(call!), 'getForecast');
    },
    { turns: [toolCallTurn('getForecast', 'call_1', { city: 'Rome' }), textTurn('Sun')] }
  );
});

test.serial('Nexus MCP summary defaults to the prefixed tool name the agent sees', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [{ ...server, prefix: 'weather' }, 'Weather in Rome?'] });
      const result = await handle.result();
      t.is(result.toolResults[0]?.status, 'success');
      const [, call] = await scheduledOperations(handle);
      // The operation has the server's tool name. The summary has the agent's.
      t.is(call!.nexusOperationScheduledEventAttributes?.operation, 'getForecast');
      t.is(summary(call!), 'weather_getForecast');
    },
    { turns: [toolCallTurn('weather_getForecast', 'call_1', { city: 'Rome' }), textTurn('Sun')] }
  );
});

test.serial('Nexus MCP list_tools keeps a deadline when only startToCloseTimeout is set', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [server, 'Weather in Rome?'] });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);

      t.is(seconds(listTools!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
      t.is(seconds(call!.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), undefined);
      t.is(seconds(call!.nexusOperationScheduledEventAttributes?.startToCloseTimeout), 300);
    },
    {
      turns: [toolCallTurn('getForecast', 'call_1', { city: 'Rome' }), textTurn('Sun')],
      nexusOperationOptions: { startToCloseTimeout: '5 minutes' },
    }
  );
});

test.serial('Nexus MCP treats a zero timeout as unset', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, {
        args: [server, 'Weather in Rome?'],
        workflowExecutionTimeout: '10 minutes',
      });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);
      for (const event of [listTools!, call!]) {
        t.is(seconds(event.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
      }
    },
    {
      turns: [toolCallTurn('getForecast', 'call_1', { city: 'Rome' }), textTurn('Sun')],
      nexusOperationOptions: { scheduleToCloseTimeout: 0, startToCloseTimeout: '0 seconds' },
    }
  );
});

test.serial('Nexus MCP options apply to every operation', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [server, 'Weather in Rome?'] });
      await handle.result();
      const [listTools, call] = await scheduledOperations(handle);

      for (const event of [listTools!, call!]) {
        t.is(seconds(event.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 120);
        t.is(seconds(event.nexusOperationScheduledEventAttributes?.scheduleToStartTimeout), 90);
        t.is(summary(event), 'weather');
      }
    },
    {
      turns: [toolCallTurn('getForecast', 'call_1', { city: 'Rome' }), textTurn('Sun')],
      nexusOperationOptions: { scheduleToCloseTimeout: '2 minutes', scheduleToStartTimeout: '90 seconds', summary: 'weather' },
    }
  );
});

test.serial('Nexus MCP applies prefix and toolFilters with Strands rules', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    t.deepEqual(await executeWorkflow(nexusMcpListTools, { args: [server, 'filters'] }), ['weather_getForecast']);
  });
});

test.serial('Nexus MCP reads the getters of an options object and copies event groups', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const expected = ['failForecast', 'getForecast', 'slowForecast'];
    t.deepEqual(await executeWorkflow(nexusMcpListTools, { args: [server, 'getters'] }), expected);
    t.deepEqual(await executeWorkflow(nexusMcpListTools, { args: [server, 'eventGroups'] }), expected);
  });
});

async function assertFailure(
  t: ExecutionContext<BaseContext>,
  run: Promise<unknown>,
  type: string,
  message?: RegExp
): Promise<void> {
  const err = await t.throwsAsync(run, { instanceOf: WorkflowFailedError });
  t.true(err!.cause instanceof ApplicationFailure, String(err!.cause));
  t.is((err!.cause as ApplicationFailure).type, type);
  t.true((err!.cause as ApplicationFailure).nonRetryable);
  if (message) t.regex(err!.cause!.message, message);
}

for (const [title, overrides] of [
  ['an empty service', { service: '' }],
  ['a service that is not a string', { service: 5 }],
  ['an option NexusMCPServer does not have', { url: 'http://localhost' }],
  ['an McpClient option NexusMCPServer does not support', { tasksConfig: {} }],
  ['a prefix that is not a string', { prefix: 5 }],
  ['toolFilters that are not an object', { toolFilters: 'get' }],
  ['a tool filter matcher that is not a string, RegExp or function', { toolFilters: { allowed: [5] } }],
  ['an unknown Nexus operation option', { nexusOperationOptions: { bogus: 1 } }],
  ['a negative timeout', { nexusOperationOptions: { scheduleToCloseTimeout: -1000 } }],
  ['a timeout that is not a duration', { nexusOperationOptions: { startToCloseTimeout: 'soon' } }],
  ['a summary that is not a string', { nexusOperationOptions: { summary: 5 } }],
  ['an unknown cancellation type', { nexusOperationOptions: { cancellationType: 'NEVER' } }],
  ['event groups that are not an array', { nexusOperationOptions: { eventGroups: 'group' } }],
  ['an event group that is not a marker', { nexusOperationOptions: { eventGroups: ['group'] } }],
  ['a null timeout', { nexusOperationOptions: { scheduleToCloseTimeout: null } }],
  ['a null summary', { nexusOperationOptions: { summary: null } }],
  ['options that are not an object', { nexusOperationOptions: [] }],
  ['options that are false', { nexusOperationOptions: false }],
  ['options that are null', { nexusOperationOptions: null }],
] as const) {
  test.serial(`Nexus MCP fails the Workflow for ${title}`, async (t) => {
    const { startWorkflow } = helpers(t);
    await withNexusWorker(t, async (server) => {
      const handle = await startWorkflow(nexusMcpListTools, { args: [{ ...server, ...overrides } as never, 'plain'] });
      await assertFailure(t, handle.result(), 'MCPUnsupportedOption');
      // The options are refused before any operation is scheduled.
      t.is((await scheduledOperations(handle)).length, 0);
    });
  });
}

test.serial('Nexus MCP fails the Workflow for an event group lookalike', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    await assertFailure(t, executeWorkflow(nexusMcpListTools, { args: [server, 'lookalike'] }), 'MCPUnsupportedOption');
  });
});

for (const [service, message] of [
  ['ReservedTools', /tool name "list_tools" is reserved/],
  ['BadName', /must contain only alphanumeric characters, hyphens, and underscores, got "get\.forecast"/],
  ['NormalizedNames', /"get-forecast" and "get_forecast" differ only by '-' or '_'/],
  ['BadDescription', /description that is not a string/],
  ['BadRequired', /required list that is not an array of strings/],
] as const) {
  test.serial(`Nexus MCP fails the Workflow for an invalid tool list from ${service}`, async (t) => {
    const { startWorkflow } = helpers(t);
    await withNexusWorker(t, async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [{ ...server, service }, 'hello'] });
      await assertFailure(t, handle.result(), 'MCPError', message);
      // The agent refuses the list, so only list_tools was scheduled.
      t.is((await scheduledOperations(handle)).length, 1);
    });
  });
}

test.serial('Nexus MCP fails the Workflow for a tool name listed twice', async (t) => {
  const { executeWorkflow } = helpers(t);
  await withNexusWorker(t, async (server) => {
    const err = await t.throwsAsync(
      executeWorkflow(nexusMcpAgent, { args: [{ ...server, service: 'DuplicateTools' }, 'hello'] }),
      { instanceOf: WorkflowFailedError }
    );
    t.true(err!.cause instanceof ApplicationFailure, String(err!.cause));
    t.true((err!.cause as ApplicationFailure).nonRetryable);
    t.regex(err!.cause!.message, /more than once/);
  });
});

test.serial('Workflow cancellation cancels the Nexus MCP operation', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [server, 'Forecast for Oslo?'] });
      const backingWorkflowId = await startedOperationWorkflowId(handle);

      await handle.cancel();
      const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
      t.true(err!.cause instanceof CancelledFailure, String(err!.cause));
      await assertCancelled(t, backingWorkflowId);
      // The default cancellation type waits until the operation is cancelled before the run ends.
      const types = ((await handle.fetchHistory()).events ?? []).map((event) => event.eventType);
      const operationCancelled = types.indexOf(EventType.EVENT_TYPE_NEXUS_OPERATION_CANCELED);
      t.true(operationCancelled >= 0);
      t.true(operationCancelled < types.indexOf(EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED));
    },
    { turns: [toolCallTurn('slowForecast', 'call_1', { city: 'Oslo', wait: true }), textTurn('unreachable')] }
  );
});

test.serial('agent.cancel() cancels the Nexus MCP operation', async (t) => {
  const { startWorkflow } = helpers(t);
  await withNexusWorker(
    t,
    async (server) => {
      const handle = await startWorkflow(nexusMcpAgent, { args: [server, 'Forecast for Oslo?', true] });
      const backingWorkflowId = await startedOperationWorkflowId(handle);

      await handle.signal(cancelAgent);
      const result = await handle.result();
      t.is(result.stopReason, 'cancelled');
      t.is(result.toolResults.length, 1);
      t.is(result.toolResults[0]!.status, 'error');
      await assertCancelled(t, backingWorkflowId);
      const types = ((await handle.fetchHistory()).events ?? []).map((event) => event.eventType);
      t.true(types.includes(EventType.EVENT_TYPE_NEXUS_OPERATION_CANCELED));
    },
    { turns: [toolCallTurn('slowForecast', 'call_1', { city: 'Oslo', wait: true }), textTurn('unreachable')] }
  );
});
