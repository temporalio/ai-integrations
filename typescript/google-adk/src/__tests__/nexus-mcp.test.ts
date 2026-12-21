/**
 * `NexusMCPToolset`: ADK agents calling the tools of a Nexus-backed MCP server. The Worker
 * runs the caller Workflows and serves the Nexus services of `./nexus-mcp-service`.
 */

import path from 'node:path';

import test, { type ExecutionContext } from 'ava';
import type { BaseLlm } from '@google/adk';
import { ApplicationFailure, defaultPayloadConverter } from '@temporalio/common';
import type { TestWorkflowEnvironment } from '@temporalio/testing';
import { Worker } from '@temporalio/worker';

import { GoogleAdkPlugin } from '../index';
import type { NexusMCPToolsetOptions } from '../nexus-mcp';
import {
  MCP_ERROR_FAILURE_TYPE,
  MCP_RESOURCES_UNSUPPORTED_FAILURE_TYPE,
  UNSUPPORTED_FAILURE_TYPE,
} from '../workflow';
import { FakeLlm } from '../testing';
import { getWorkflowBundle, REUSE_V8_CONTEXT, setupTestEnv, ToolCallingLlm, uid, withWorker } from './helpers';
import { nexusServices } from './nexus-mcp-service';
import {
  abortCall,
  finishForecast,
  nexusMcpAbort,
  nexusMcpAgent,
  nexusMcpBuiltOptions,
  nexusMcpCallTool,
  nexusMcpGatedCall,
  nexusMcpHasAtob,
  nexusMcpListTools,
  nexusMcpLoadResources,
  nexusMcpWaitForSlowForecast,
} from './nexus-mcp-workflows';

const getEnv = setupTestEnv(test);

const nexusWorkflowsPath = path.resolve(__dirname, '../../src/__tests__/nexus-mcp-workflows.ts');

type WorkflowHandle = Awaited<ReturnType<TestWorkflowEnvironment['client']['workflow']['start']>>;
type HistoryEvent = NonNullable<Awaited<ReturnType<WorkflowHandle['fetchHistory']>>['events']>[number];

/** Model names: `call:<tool>` calls that tool with `{ city: 'Boston' }`, then answers. */
function modelProvider(model: string): BaseLlm {
  return model.startsWith('call:')
    ? new ToolCallingLlm({ model, toolName: model.slice('call:'.length), toolArgs: { city: 'Boston' } })
    : new FakeLlm({ model });
}

function plugin(): GoogleAdkPlugin {
  return new GoogleAdkPlugin({ modelProvider });
}

interface NexusContext {
  taskQueue: string;
  options: (service?: string, extra?: Partial<NexusMCPToolsetOptions>) => NexusMCPToolsetOptions;
  start: <A extends unknown[], R>(workflow: (...args: A) => Promise<R>, args: A) => Promise<WorkflowHandle>;
}

/**
 * Run fn with a Worker that runs the Workflows and serves the Nexus services, and an endpoint
 * that routes to the Worker's task queue.
 */
async function withNexusWorker(t: ExecutionContext, fn: (ctx: NexusContext) => Promise<void>): Promise<void> {
  const env = getEnv();
  const taskQueue = uid('adk-nexus-mcp');
  const endpointName = uid('nexus-mcp').replace(/[^a-zA-Z0-9-]/g, '-');
  const endpoint = await env.createNexusEndpoint(endpointName, taskQueue);
  t.teardown(() => env.deleteNexusEndpoint(endpoint));
  await withWorker(
    env,
    { taskQueue, plugins: [plugin()], workflowsPath: nexusWorkflowsPath, nexusServices, maxCachedWorkflows: 100 },
    () =>
      fn({
        taskQueue,
        options: (service = 'Weather', extra = {}) => ({ service, endpoint: endpointName, ...extra }),
        start: (workflow, args) =>
          env.client.workflow.start(workflow as never, { taskQueue, workflowId: uid('wf-nexus-mcp'), args } as never),
      })
  );
}

async function scheduledOperations(handle: WorkflowHandle): Promise<HistoryEvent[]> {
  const history = await handle.fetchHistory();
  return (history.events ?? []).filter((event) => event.nexusOperationScheduledEventAttributes != null);
}

function seconds(duration: { seconds?: unknown } | null | undefined): number | undefined {
  return duration?.seconds == null ? undefined : Number(duration.seconds);
}

function summary(event: HistoryEvent): string | undefined {
  const payload = event.userMetadata?.summary;
  return payload ? defaultPayloadConverter.fromPayload<string>(payload) : undefined;
}

async function waitFor(predicate: () => Promise<boolean>, timeoutMs = 20_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!(await predicate())) {
    if (Date.now() > deadline) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}

/** Wait until slowForecast has started, and return the backing Workflow ID. */
async function backingWorkflowId(handle: WorkflowHandle): Promise<string> {
  let requestId: string | undefined;
  await waitFor(async () => {
    const events = (await handle.fetchHistory()).events ?? [];
    const started = events.some((event) => event.nexusOperationStartedEventAttributes != null);
    const scheduled = events.find((event) => event.nexusOperationScheduledEventAttributes?.operation === 'slowForecast');
    requestId = started ? (scheduled?.nexusOperationScheduledEventAttributes?.requestId ?? undefined) : undefined;
    return requestId !== undefined;
  });
  return `forecast-${requestId!}`;
}

async function failureOf(handle: WorkflowHandle): Promise<ApplicationFailure> {
  const err = await handle.result().then(
    () => undefined,
    (e: unknown) => e
  );
  const cause = (err as { cause?: unknown } | undefined)?.cause;
  if ((err as Error | undefined)?.name !== 'WorkflowFailedError' || !(cause instanceof ApplicationFailure)) {
    throw new Error(`expected an ApplicationFailure, got ${String(err)}`);
  }
  return cause;
}

test.serial('an agent calls a Nexus tool, and the run replays', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const handle = await start(nexusMcpAgent, ['call:getForecast', options()]);
    const text = await handle.result();
    // ToolCallingLlm answers with the function response and the declarations it was given.
    t.regex(text, /^tool=getForecast; /);
    const response = JSON.parse(/response=(.*); declarations=/.exec(text)![1]!) as Record<string, unknown>;
    t.deepEqual(response['structuredContent'], { city: 'Boston', forecast: 'sun' });
    t.falsy(response['isError']);
    t.regex(text, /declarations=.*getForecast\(city\)/);
    t.regex(text, /slowForecast\(city\)/);

    // ADK lists the tools on each model turn, as it does for its own MCPToolset.
    const operations = (await scheduledOperations(handle)).map((event) => [
      event.nexusOperationScheduledEventAttributes?.operation,
      summary(event),
    ]);
    t.deepEqual(
      operations.filter(([operation]) => operation !== 'list_tools'),
      [['getForecast', 'adk.mcp Weather.getForecast']]
    );
    t.true(operations.length > 1);
    t.true(
      operations.every(([operation, name]) => operation === 'getForecast' || name === 'adk.mcp Weather.listTools')
    );

    const workflowBundle = await getWorkflowBundle({ workflowsPath: nexusWorkflowsPath, plugins: [plugin()] });
    await Worker.runReplayHistory(
      { workflowBundle, reuseV8Context: REUSE_V8_CONTEXT, plugins: [plugin()] },
      await handle.fetchHistory()
    );
  });
});

test.serial('a long-running Nexus tool completes', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const handle = await start(nexusMcpAgent, ['call:slowForecast', options()]);
    const backing = await backingWorkflowId(handle);
    await getEnv().client.workflow.getHandle(backing).signal(finishForecast);
    const text = await handle.result();
    t.regex(text, /"structuredContent":\{"city":"Boston","forecast":"rain"\}/);
  });
});

test.serial('the tool declaration is the one ADK builds for an MCP tool', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const { names, declarations } = await (await start(nexusMcpListTools, [options()])).result();
    t.deepEqual(names, ['getForecast', 'slowForecast', 'failForecast']);
    t.deepEqual(declarations[0], {
      name: 'getForecast',
      description: 'Get the forecast for a city.',
      parameters: {
        type: 'OBJECT',
        properties: { city: { type: 'STRING', description: 'The city.' } },
        required: ['city'],
      },
      response: {
        type: 'OBJECT',
        properties: { city: { type: 'STRING' }, forecast: { type: 'STRING' } },
        required: ['city', 'forecast'],
      },
    });
  });
});

test.serial('prefix and toolFilter work as on ADK MCPToolset', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const listed = await (
      await start(nexusMcpListTools, [options('Weather', { prefix: 'wx', toolFilter: ['wx_getForecast'] })])
    ).result();
    t.deepEqual(listed.names, ['wx_getForecast']);
    t.is((listed.declarations[0] as { name: string }).name, 'wx_getForecast');

    const predicate = await (await start(nexusMcpListTools, [options(), 'slow'])).result();
    t.deepEqual(predicate.names, ['slowForecast']);

    // The original name reaches the operation.
    const handle = await start(nexusMcpAgent, ['call:wx_getForecast', options('Weather', { prefix: 'wx' })]);
    t.regex(await handle.result(), /^tool=wx_getForecast; .*"forecast":"sun"/);
    const operations = await scheduledOperations(handle);
    t.true(operations.some((event) => event.nexusOperationScheduledEventAttributes?.operation === 'getForecast'));
  });
});

test.serial('a failed operation returns an isError result', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const result = (await (
      await start(nexusMcpCallTool, [options(), 'failForecast', { city: 'Oslo' }])
    ).result()) as { isError?: boolean; content: Array<{ text: string }> };
    t.true(result.isError);
    t.is(result.content[0]?.text, 'unknown city');
  });
});

test.serial('an MCP image result reaches ADK unchanged', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const result = await (await start(nexusMcpCallTool, [options('ImageTools'), 'screenshot', {}])).result();
    t.deepEqual(result, { content: [{ type: 'image', data: 'aGVsbG8=', mimeType: 'image/png' }] });
    // The toolset installs atob only in its own Workflow.
    t.false(await (await start(nexusMcpHasAtob, [])).result());
  });
});

test.serial('operation options apply, with defaults for timeouts and summaries', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const defaults = await start(nexusMcpCallTool, [options(), 'getForecast', { city: 'Oslo' }]);
    await defaults.result();
    const [listDefault, callDefault] = await scheduledOperations(defaults);
    t.is(seconds(listDefault?.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
    t.is(seconds(callDefault?.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);

    // A zero timeout is unset, so the defaults apply. startToCloseTimeout does not bound list_tools.
    const custom = await start(nexusMcpCallTool, [
      options('Weather', {
        nexusOperationOptions: { scheduleToCloseTimeout: 0, startToCloseTimeout: '2 minutes', summary: 'weather' },
      }),
      'getForecast',
      { city: 'Oslo' },
    ]);
    await custom.result();
    const [list, call] = await scheduledOperations(custom);
    t.is(seconds(list?.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), 60);
    t.is(seconds(call?.nexusOperationScheduledEventAttributes?.scheduleToCloseTimeout), undefined);
    t.is(seconds(call?.nexusOperationScheduledEventAttributes?.startToCloseTimeout), 120);
    t.deepEqual([list, call].map((event) => summary(event!)), ['weather', 'weather']);

    const grouped = await start(nexusMcpBuiltOptions, ['eventGroups', options()]);
    t.like(await grouped.result(), { structuredContent: { forecast: 'sun' } });
  });
});

test.serial('options are read once', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    t.like(await (await start(nexusMcpBuiltOptions, ['getter', options()])).result(), {
      structuredContent: { city: 'Oslo' },
    });
  });
});

const badOptions: Array<[string, Partial<NexusMCPToolsetOptions> & Record<string, unknown>, RegExp]> = [
  ['an option of TemporalMCPToolset', { name: 'weather' }, /does not support the options: name/],
  ['an empty service', { service: ' ' }, /service must be a string that is not empty/],
  ['an empty endpoint', { endpoint: '' }, /endpoint must be a string that is not empty/],
  ['a bad toolFilter', { toolFilter: 'getForecast' as never }, /toolFilter must be/],
  ['a bad prefix', { prefix: 3 as never }, /prefix must be a string/],
  ['a bad requireConfirmation', { requireConfirmation: 'yes' as never }, /requireConfirmation must be/],
  ['an unknown operation option', { nexusOperationOptions: { retry: {} } as never }, /unknown Nexus operation options: retry/],
  ['a negative timeout', { nexusOperationOptions: { scheduleToCloseTimeout: -1 } }, /scheduleToCloseTimeout must be/],
  ['a timeout that is not a duration', { nexusOperationOptions: { startToCloseTimeout: 'soon' as never } }, /startToCloseTimeout must be/],
  ['a bad summary', { nexusOperationOptions: { summary: 3 as never } }, /summary must be a string/],
  ['a bad cancellation type', { nexusOperationOptions: { cancellationType: 'NOW' as never } }, /cancellationType must be one of/],
  ['operation options that are not an object', { nexusOperationOptions: null as never }, /nexusOperationOptions must be an object/],
];

test.serial('bad options fail the Workflow before any operation', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    for (const [label, extra, message] of badOptions) {
      const handle = await start(nexusMcpCallTool, [{ ...options(), ...extra } as NexusMCPToolsetOptions, 'getForecast', {}]);
      const failure = await failureOf(handle);
      t.is(failure.type, UNSUPPORTED_FAILURE_TYPE, label);
      t.true(failure.nonRetryable, label);
      t.regex(failure.message, message, label);
      t.deepEqual(await scheduledOperations(handle), [], label);
    }
    for (const kind of ['lookalikeEventGroups', 'notObject'] as const) {
      const failure = await failureOf(await start(nexusMcpBuiltOptions, [kind, options()]));
      t.is(failure.type, UNSUPPORTED_FAILURE_TYPE, kind);
      t.true(failure.nonRetryable, kind);
    }
  });
});

test.serial('an invalid tool list fails the Workflow', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const cases: Array<[string, RegExp]> = [
      ['ReservedTools', /tool name "list_tools" is reserved/],
      ['BadDescription', /description that is not a string/],
      ['BadRequired', /required list that is not an array of strings/],
      ['BadSchema', /tool "lookup": /],
    ];
    for (const [service, message] of cases) {
      const failure = await failureOf(await start(nexusMcpListTools, [options(service)]));
      t.is(failure.type, MCP_ERROR_FAILURE_TYPE, service);
      t.true(failure.nonRetryable, service);
      t.regex(failure.message, message, service);
    }
  });
});

test.serial('only the tools that pass the filter are checked, as ADK builds only their declarations', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const byName = await (await start(nexusMcpListTools, [options('MixedTools', { toolFilter: ['good'] })])).result();
    t.deepEqual(byName.names, ['good']);
    const byPredicate = await (await start(nexusMcpListTools, [options('MixedTools'), 'go'])).result();
    t.deepEqual(byPredicate.names, ['good']);
    const unfiltered = await failureOf(await start(nexusMcpListTools, [options('MixedTools')]));
    t.is(unfiltered.type, MCP_ERROR_FAILURE_TYPE);
    t.regex(unfiltered.message, /tool "bad" has a description that is not a string/);
  });
});

test.serial('requireConfirmation gates the call before the operation starts', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const handle = await start(nexusMcpGatedCall, [options()]);
    const { result, hints } = (await handle.result()) as { result: unknown; hints: string[] };
    t.deepEqual(result, { error: 'This tool call requires confirmation, please approve or reject.' });
    t.is(hints.length, 1);
    const operations = await scheduledOperations(handle);
    t.deepEqual(
      operations.map((event) => event.nexusOperationScheduledEventAttributes?.operation),
      ['list_tools']
    );
  });
});

test.serial('loadMcpResourceTool refuses a NexusMCPToolset', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const failure = await failureOf(await start(nexusMcpLoadResources, [options()]));
    t.is(failure.type, MCP_RESOURCES_UNSUPPORTED_FAILURE_TYPE);
    t.true(failure.nonRetryable);
  });
});

test.serial("ADK's abort signal cancels the operation", async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const handle = await start(nexusMcpAbort, [options()]);
    const backing = await backingWorkflowId(handle);
    await handle.signal(abortCall);
    t.is(await handle.result(), 'NexusOperationFailure: CancelledFailure');
    await waitFor(
      async () => (await getEnv().client.workflow.getHandle(backing).describe()).status.name === 'CANCELLED'
    );
    t.pass();
  });
});

test.serial('Workflow cancellation cancels the operation, and the Workflow waits for it', async (t) => {
  await withNexusWorker(t, async ({ options, start }) => {
    const handle = await start(nexusMcpWaitForSlowForecast, [
      options('Weather', { nexusOperationOptions: { cancellationType: 'WAIT_CANCELLATION_COMPLETED' } }),
    ]);
    const backing = await backingWorkflowId(handle);
    await handle.cancel();
    await t.throwsAsync(handle.result(), { name: 'WorkflowFailedError' });
    // WAIT_CANCELLATION_COMPLETED: the caller closes after the backing Workflow is cancelled.
    const backingDescription = await getEnv().client.workflow.getHandle(backing).describe();
    t.is(backingDescription.status.name, 'CANCELLED');
    const callerEvents = (await handle.fetchHistory()).events ?? [];
    t.true(callerEvents.some((event) => event.nexusOperationCanceledEventAttributes != null));
  });
});
