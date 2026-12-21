/**
 * Workflows for the Nexus-backed MCP tests. A separate bundle from `./workflows`, so the
 * other suites do not bundle `@temporalio/nexus-mcp`.
 */

import { InMemoryRunner, isFinalResponse, LlmAgent, stringifyContent, type Context } from '@google/adk';
import { condition, createEventGroup, defineSignal, setHandler, type EventGroupMarker } from '@temporalio/workflow';

import { NexusMCPToolset, type NexusMCPToolsetOptions } from '../nexus-mcp';
import { loadMcpResourceTool, TemporalModel, type TemporalMCPToolset } from '../workflow';
import type { Forecast, ForecastInput } from './nexus-mcp-service';

export const finishForecast = defineSignal('finishForecast');

/** Backs the asynchronous `slowForecast` operation. Waits for {@link finishForecast}. */
export async function nexusForecastBackingWorkflow(input: ForecastInput): Promise<Forecast> {
  let finished = false;
  setHandler(finishForecast, () => {
    finished = true;
  });
  await condition(() => finished);
  return { city: input.city, forecast: 'rain' };
}

/** Runs one agent turn with the toolset and returns the final text. */
export async function nexusMcpAgent(model: string, options: NexusMCPToolsetOptions): Promise<string> {
  const agent = new LlmAgent({
    name: 'forecaster',
    model: new TemporalModel(model),
    instruction: 'Answer with the forecast.',
    tools: [new NexusMCPToolset(options)],
  });
  const runner = new InMemoryRunner({ agent });
  let finalText = '';
  for await (const event of runner.runEphemeral({
    userId: 'test-user',
    newMessage: { role: 'user', parts: [{ text: 'Weather in Boston?' }] },
  })) {
    if (isFinalResponse(event)) {
      finalText = stringifyContent(event);
    }
  }
  return finalText;
}

/** The names and declarations of the tools, with and without a context for a predicate filter. */
export async function nexusMcpListTools(
  options: NexusMCPToolsetOptions,
  filterPrefix?: string
): Promise<{ names: string[]; declarations: unknown[] }> {
  const toolset = new NexusMCPToolset({
    ...options,
    ...(filterPrefix !== undefined && { toolFilter: (tool) => tool.name.startsWith(filterPrefix) }),
  });
  const tools = await toolset.getTools(filterPrefix === undefined ? undefined : ({} as never));
  return { names: tools.map((tool) => tool.name), declarations: tools.map((tool) => tool._getDeclaration()) };
}

/** Calls one tool directly and returns its result. */
export async function nexusMcpCallTool(
  options: NexusMCPToolsetOptions,
  name: string,
  args: Record<string, unknown>
): Promise<unknown> {
  const tools = await new NexusMCPToolset(options).getTools();
  const tool = tools.find((candidate) => candidate.name === name);
  if (!tool) throw new Error(`no tool ${name}`);
  return await tool.runAsync({ args, toolContext: {} as never });
}

/** Constructs a toolset with options built in the Workflow, which a test cannot pass as JSON. */
export async function nexusMcpBuiltOptions(
  kind: 'getter' | 'eventGroups' | 'lookalikeEventGroups' | 'notObject',
  options: NexusMCPToolsetOptions
): Promise<unknown> {
  if (kind === 'getter') {
    let reads = 0;
    const tricky = {
      ...options,
      get service(): string {
        reads += 1;
        return reads === 1 ? options.service : '';
      },
    };
    return await nexusMcpCallTool(tricky, 'getForecast', { city: 'Oslo' });
  }
  if (kind === 'eventGroups') {
    const eventGroups: EventGroupMarker[] = [createEventGroup('weather tools')];
    const toolset = new NexusMCPToolset({ ...options, nexusOperationOptions: { eventGroups } });
    // The toolset keeps a copy, so this later change has no effect.
    eventGroups.push('not a marker' as unknown as EventGroupMarker);
    const tools = await toolset.getTools();
    return await tools.find((tool) => tool.name === 'getForecast')!.runAsync({
      args: { city: 'Oslo' },
      toolContext: {} as never,
    });
  }
  if (kind === 'lookalikeEventGroups') {
    const lookalike = { withScope: async <T>(fn: () => Promise<T>) => await fn() } as unknown as EventGroupMarker;
    return new NexusMCPToolset({ ...options, nexusOperationOptions: { eventGroups: [lookalike] } });
  }
  return new NexusMCPToolset(42 as never);
}

export const abortCall = defineSignal('abortCall');

/** Starts slowForecast and aborts ADK's signal on {@link abortCall}. Returns the error name. */
export async function nexusMcpAbort(options: NexusMCPToolsetOptions): Promise<string> {
  const tools = await new NexusMCPToolset(options).getTools();
  const tool = tools.find((candidate) => candidate.name === 'slowForecast')!;
  const controller = new AbortController();
  setHandler(abortCall, () => controller.abort());
  try {
    await tool.runAsync({ args: { city: 'Oslo' }, toolContext: { abortSignal: controller.signal } as never });
    return 'completed';
  } catch (err) {
    return `${(err as Error).name}: ${((err as Error).cause as Error | undefined)?.name}`;
  }
}

/** Calls slowForecast and waits. Workflow cancellation reaches the operation. */
export async function nexusMcpWaitForSlowForecast(options: NexusMCPToolsetOptions): Promise<unknown> {
  return await nexusMcpCallTool(options, 'slowForecast', { city: 'Oslo' });
}

/** Calls a gated tool without a confirmation. Returns the gate's result. */
export async function nexusMcpGatedCall(options: NexusMCPToolsetOptions): Promise<unknown> {
  const tools = await new NexusMCPToolset({ ...options, requireConfirmation: true }).getTools();
  const tool = tools.find((candidate) => candidate.name === 'getForecast')!;
  const hints: string[] = [];
  const toolContext = {
    actions: { skipSummarization: false },
    requestConfirmation: ({ hint }: { hint?: string }) => hints.push(hint ?? ''),
  } as unknown as Context;
  const result = await tool.runAsync({ args: { city: 'Oslo' }, toolContext });
  return { result, hints };
}

/** Passes the toolset to loadMcpResourceTool. */
export async function nexusMcpLoadResources(options: NexusMCPToolsetOptions): Promise<void> {
  loadMcpResourceTool(new NexusMCPToolset(options) as unknown as TemporalMCPToolset);
}

/** Whether this Workflow sees the `atob` global. It never constructs a toolset. */
export async function nexusMcpHasAtob(): Promise<boolean> {
  return typeof (globalThis as Record<string, unknown>).atob !== 'undefined';
}
