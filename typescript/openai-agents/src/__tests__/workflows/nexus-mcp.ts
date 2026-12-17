import { Agent, RunContext, defineToolInputGuardrail, defineToolOutputGuardrail, ToolGuardrailFunctionOutputFactory, type MCPServer } from '@openai/agents-core';
import { condition, createEventGroup, defineSignal, setHandler, workflowInfo, type EventGroupMarker } from '@temporalio/workflow';
import type { NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';
import { WorkflowStream } from '@temporalio/workflow-streams/workflow';
import { NexusMCPServer, TemporalOpenAIRunner, type NexusMCPServerOptions } from '../../workflow';

// Must match the service name in stubs/nexus-mcp.ts.
const SERVICE = 'nexusMcpWeather';
// Must match the service name of duplicateToolsHandler in stubs/nexus-mcp.ts.
const DUPLICATE_TOOLS_SERVICE = 'nexusMcpDuplicateTools';
// Must match the service name of reservedToolHandler in stubs/nexus-mcp.ts.
const RESERVED_TOOL_SERVICE = 'nexusMcpReservedTool';
// Must match the service name of malformedToolHandler in stubs/nexus-mcp.ts.
const MALFORMED_TOOL_SERVICE = 'nexusMcpMalformedTool';
// Must match the service name of changingToolsHandler in stubs/nexus-mcp.ts.
const CHANGING_TOOLS_SERVICE = 'nexusMcpChangingTools';

export interface NexusMcpAgentInput {
  endpoint: string;
  prompt: string;
  allowedToolNames?: string[];
  /** Uses a callable filter that hides this tool. */
  blockedByCallable?: string;
  useStructuredContent?: boolean;
  nexusOperationOptions?: NexusOperationOptions;
  /** Runs the agent with `stream: true` and consumes the events. */
  stream?: boolean;
}

export async function nexusMcpAgentWorkflow(input: NexusMcpAgentInput): Promise<string> {
  const server: NexusMCPServer = new NexusMCPServer({
    service: SERVICE,
    endpoint: input.endpoint,
    toolFilter: input.blockedByCallable
      ? // The filter also checks the context the agent passes.
        async ({ agent, serverName }, tool) =>
          agent.name === 'NexusMcpAgent' && serverName === server.name && tool.name !== input.blockedByCallable
      : input.allowedToolNames
        ? { allowedToolNames: input.allowedToolNames }
        : undefined,
    useStructuredContent: input.useStructuredContent,
    nexusOperationOptions: input.nexusOperationOptions,
  });
  const agent = new Agent({
    name: 'NexusMcpAgent',
    instructions: 'Use the weather tools.',
    model: 'gpt-4o-mini',
    mcpServers: [server],
  });
  if (!input.stream) {
    const result = await new TemporalOpenAIRunner().run(agent, input.prompt, { maxTurns: 5 });
    return result.finalOutput ?? '';
  }
  new WorkflowStream();
  const runner = new TemporalOpenAIRunner({ defaultModelParams: { streamingTopic: 'events' } });
  const result = await runner.run(agent, input.prompt, { maxTurns: 5, stream: true });
  for await (const _event of result);
  await result.completed;
  return result.finalOutput ?? '';
}

export type NexusMcpBetweenRuns = 'nothing' | 'invalidate' | 'close';

/** Runs an agent twice, and calls invalidateToolsCache() or close() between the runs. */
export async function nexusMcpInvalidateWorkflow(endpoint: string, between: NexusMcpBetweenRuns): Promise<void> {
  const server = new NexusMCPServer({ service: SERVICE, endpoint });
  const agent = new Agent({ name: 'InvalidateAgent', model: 'gpt-4o-mini', mcpServers: [server] });
  await new TemporalOpenAIRunner().run(agent, 'first');
  if (between === 'invalidate') await server.invalidateToolsCache();
  if (between === 'close') await server.close();
  await new TemporalOpenAIRunner().run(agent, 'second');
}

export interface NexusMcpErrorResults {
  failedIsError: boolean | undefined;
  failedText: unknown;
  missingIsError: boolean | undefined;
  defaultName: string;
}

/** Calls a tool whose operation fails and an operation that the service does not have. */
export async function nexusMcpErrorResultsWorkflow(endpoint: string): Promise<NexusMcpErrorResults> {
  const server = new NexusMCPServer({ service: SERVICE, endpoint });
  const failed = await server.callTool('fail_tool', {});
  const missing = await server.callToolResult('no_such_tool', {});
  return {
    failedIsError: failed.isError,
    failedText: (failed[0] as { text?: unknown } | undefined)?.text,
    missingIsError: missing.isError,
    defaultName: server.name,
  };
}

export type NexusMcpRefusal =
  | 'unknownOption'
  | 'emptyEndpoint'
  | 'emptyToolName'
  | 'listToolsName'
  | 'reservedToolListed'
  | 'nullTimeout'
  | 'nullSummary'
  | 'nullCancellationType'
  | 'nullEventGroups'
  | 'meta'
  | 'toolMetaResolver'
  | 'toolMetaResolverOption'
  | 'negativeTimeout'
  | 'badDuration'
  | 'badSummary'
  | 'badCancellationType'
  | 'badEventGroups'
  | 'badEventGroupEntry'
  | 'optionsNotObject'
  | 'optionsFalse'
  | 'lookalikeMarker'
  | 'optionsNull'
  | 'unprintableTimeout'
  | 'staleListing'
  | 'malformedTool'
  | 'invalidToolList';

/** Options with a bad value, for each value refusal. */
const BAD_OPTIONS: Partial<Record<NexusMcpRefusal, Record<string, unknown>>> = {
  negativeTimeout: { scheduleToCloseTimeout: -1000 },
  badDuration: { startToCloseTimeout: 'soon' },
  badSummary: { summary: 5 },
  badCancellationType: { cancellationType: 'NEVER' },
  badEventGroups: { eventGroups: 'group' },
  badEventGroupEntry: { eventGroups: ['group'] },
  nullTimeout: { scheduleToCloseTimeout: null },
  nullSummary: { summary: null },
  nullCancellationType: { cancellationType: null },
  nullEventGroups: { eventGroups: null },
  // String() of this value throws.
  unprintableTimeout: { scheduleToCloseTimeout: { toString: null } },
  // Has the public EventGroupMarker shape, but is not from createEventGroup().
  lookalikeMarker: { eventGroups: [{ withScope: async (fn: () => Promise<unknown>) => await fn() }] },
};

export async function nexusMcpRefusalWorkflow(endpoint: string, refusal: NexusMcpRefusal): Promise<void> {
  if (refusal === 'unknownOption') {
    new NexusMCPServer({
      service: SERVICE,
      endpoint,
      nexusOperationOptions: { retryPolicy: {} } as unknown as NexusOperationOptions,
    });
    return;
  }
  const badOptions = BAD_OPTIONS[refusal];
  if (badOptions) {
    const server = new NexusMCPServer({
      service: SERVICE,
      endpoint,
      nexusOperationOptions: badOptions as NexusOperationOptions,
    });
    await server.listTools();
    return;
  }
  if (refusal === 'optionsNotObject' || refusal === 'optionsFalse' || refusal === 'optionsNull') {
    const value = { optionsNotObject: [], optionsFalse: false, optionsNull: null }[refusal];
    const nexusOperationOptions = value as unknown as NexusOperationOptions;
    new NexusMCPServer({ service: SERVICE, endpoint, nexusOperationOptions });
    return;
  }
  if (refusal === 'staleListing') {
    // The cache is invalidated while list_tools runs, so the listing is stale when it completes.
    const server = new NexusMCPServer({ service: SERVICE, endpoint });
    const listing = server.listTools();
    await server.invalidateToolsCache();
    await listing;
    return;
  }
  if (refusal === 'malformedTool') {
    await new NexusMCPServer({ service: MALFORMED_TOOL_SERVICE, endpoint }).listTools();
    return;
  }
  if (refusal === 'reservedToolListed') {
    await new NexusMCPServer({ service: RESERVED_TOOL_SERVICE, endpoint }).listTools();
    return;
  }
  if (refusal === 'invalidToolList') {
    await new NexusMCPServer({ service: DUPLICATE_TOOLS_SERVICE, endpoint }).listTools();
    return;
  }
  if (refusal === 'emptyEndpoint') {
    new NexusMCPServer({ service: SERVICE, endpoint: ' ' });
    return;
  }
  const server = new NexusMCPServer({ service: SERVICE, endpoint });
  if (refusal === 'toolMetaResolverOption') {
    new NexusMCPServer({ service: SERVICE, endpoint, toolMetaResolver: () => ({}) } as NexusMCPServerOptions);
    return;
  }
  if (refusal === 'toolMetaResolver') {
    // Set on the server, as on a native MCP server.
    (server as MCPServer).toolMetaResolver = () => ({ tenant: 't1' });
    return;
  }
  if (refusal === 'emptyToolName') {
    await server.callTool('', {});
  } else if (refusal === 'listToolsName') {
    await server.callTool('list_tools', {});
  } else {
    await server.callTool('get_weather', { city: 'Boston' }, { tenant: 't1' });
  }
}

/** Calls a tool whose backing Workflow never completes. The test cancels this Workflow. */
export async function nexusMcpCancelWorkflow(endpoint: string): Promise<void> {
  const server = new NexusMCPServer({ service: SERVICE, endpoint });
  await server.callTool('blocked_tool', {});
}

export interface NexusMcpAbortResult {
  preAbortedRethrowsReason: boolean;
  abortedRethrowsReason: boolean;
}

/** The test sends this signal when the backing Workflow of the blocked tool is running. */
export const nexusMcpAbortSignal = defineSignal('abort');

/**
 * Aborts tool calls through the signal the agent passes to `callTool`. The test checks that the
 * backing Workflow of the second call is cancelled.
 */
export async function nexusMcpAbortWorkflow(endpoint: string): Promise<NexusMcpAbortResult> {
  const server = new NexusMCPServer({ service: SERVICE, endpoint });
  const reason = new Error('stop');

  const preAborted = new AbortController();
  preAborted.abort(reason);
  const preAbortedError = await server
    .callTool('get_weather', { city: 'Boston' }, undefined, { signal: preAborted.signal })
    .catch((err: unknown) => err);

  const controller = new AbortController();
  setHandler(nexusMcpAbortSignal, () => controller.abort(reason));
  const call = server.callTool('blocked_tool', {}, undefined, { signal: controller.signal }).catch((err: unknown) => err);
  const abortedError = await call;

  return { preAbortedRethrowsReason: preAbortedError === reason, abortedRethrowsReason: abortedError === reason };
}

/** Backs the async `long_forecast` tool. */
export async function nexusMcpLongForecastWorkflow(input: { city: string }): Promise<{ forecast: string }> {
  return { forecast: `Rain in ${input.city} next week` };
}

/** Backs the async `blocked_tool` tool. It waits until it is cancelled. */
export async function nexusMcpBlockedWorkflow(): Promise<string> {
  await condition(() => false);
  return 'unreachable';
}

/**
 * Constructs a server with an event group, then adds an entry that is not a marker to the caller's
 * list. The server keeps its own copy, so list_tools schedules with the marker only.
 */
export async function nexusMcpEventGroupsWorkflow(endpoint: string): Promise<number> {
  const eventGroups: EventGroupMarker[] = [createEventGroup('weather tools')];
  const server = new NexusMCPServer({ service: SERVICE, endpoint, nexusOperationOptions: { eventGroups } });
  eventGroups.push('not a marker' as unknown as EventGroupMarker);
  return (await server.listTools()).length;
}

/**
 * Runs an agent with an error function, input and output guardrails, and a custom data extractor
 * on the server. Returns the custom data of each tool output item, and whether the server exposes
 * the error function.
 */
export async function nexusMcpHooksWorkflow(endpoint: string): Promise<{ customData: unknown[]; errorFunction: boolean }> {
  const errorFunction: MCPServer['errorFunction'] = ({ error }) => `custom tool error: ${(error as Error).message}`;
  const server = new NexusMCPServer({
    service: SERVICE,
    endpoint,
    errorFunction,
    toolInputGuardrails: [
      defineToolInputGuardrail({
        name: 'no_long_forecast',
        run: async ({ toolCall }) =>
          toolCall.name === 'long_forecast'
            ? ToolGuardrailFunctionOutputFactory.rejectContent('long_forecast is blocked')
            : ToolGuardrailFunctionOutputFactory.allow(),
      }),
    ],
    toolOutputGuardrails: [
      defineToolOutputGuardrail({
        name: 'redact_sunny',
        run: async ({ output }) =>
          JSON.stringify(output).includes('Sunny')
            ? ToolGuardrailFunctionOutputFactory.rejectContent('output redacted')
            : ToolGuardrailFunctionOutputFactory.allow(),
      }),
    ],
    customDataExtractor: ({ toolName, structuredContent }) => ({ toolName, structuredContent }),
  });
  const agent = new Agent({ name: 'HooksAgent', model: 'gpt-4o-mini', mcpServers: [server] });
  const result = await new TemporalOpenAIRunner().run(agent, 'Weather?', { maxTurns: 5 });
  return {
    customData: result.newItems.flatMap((item) => (item.type === 'tool_call_output_item' ? [item.customData ?? null] : [])),
    // The agent reads errorFunction from the server when callTool throws.
    errorFunction: server.errorFunction === errorFunction,
  };
}

/**
 * Changes the list that listTools() returns and lists again. Returns the tool names and the
 * schema of get_weather from the second listing.
 */
export async function nexusMcpSnapshotWorkflow(endpoint: string): Promise<{ names: string[]; schema: unknown }> {
  const server = new NexusMCPServer({ service: SERVICE, endpoint });
  const first = await server.listTools();
  first.pop();
  first[0]!.inputSchema.properties = {};
  const second = await server.listTools();
  second.pop();
  const third = await server.listTools();
  return {
    names: third.map((tool) => tool.name).sort(),
    schema: third.find((tool) => tool.name === 'get_weather')?.inputSchema.properties,
  };
}

/** Lists tools, turns off cacheToolsList, and lists twice more. */
export async function nexusMcpCacheToggleWorkflow(endpoint: string): Promise<string[]> {
  const server = new NexusMCPServer({ service: CHANGING_TOOLS_SERVICE, endpoint });
  const names = async () => (await server.listTools()).map((tool) => tool.name).join(',');
  const listings = [await names()];
  server.cacheToolsList = false;
  listings.push(await names(), await names());
  server.cacheToolsList = true;
  listings.push(await names());
  return listings;
}

export async function nexusMcpDiscoveryCacheToggleWorkflow(endpoint: string): Promise<string[]> {
  // The agent SDK cache is keyed by server name, so each run uses its own name.
  const server = new NexusMCPServer({ service: CHANGING_TOOLS_SERVICE, endpoint, name: workflowInfo().workflowId });
  const agent = new Agent({ name: 'NexusMcpDiscoveryAgent', mcpServers: [server] });
  const discover = async () =>
    (await agent.getMcpTools(new RunContext())).map((tool) => tool.name).join(',');
  const listings = [await discover()];
  server.cacheToolsList = false;
  listings.push(await discover());
  server.cacheToolsList = true;
  listings.push(await discover());
  await server.invalidateToolsCache();
  listings.push(await discover());
  return listings;
}
