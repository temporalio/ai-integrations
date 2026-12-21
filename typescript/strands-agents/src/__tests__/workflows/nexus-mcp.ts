import { AfterToolCallEvent } from '@strands-agents/sdk';
import { condition, createEventGroup, defineSignal, setHandler, type EventGroupMarker } from '@temporalio/workflow';
import { TemporalAgent } from '../..';
import { NexusMCPServer, type NexusMCPServerOptions } from '../../nexus-mcp';

export interface Forecast {
  city: string;
  forecast: string;
}

export const releaseForecast = defineSignal('releaseForecast');
export const cancelAgent = defineSignal('cancelAgent');

/** Backs the asynchronous Nexus MCP tool. With `wait`, it runs until it gets `releaseForecast`. */
export async function forecastBackingWorkflow(input: { city: string; wait?: boolean }): Promise<Forecast> {
  let released = !input.wait;
  setHandler(releaseForecast, () => {
    released = true;
  });
  await condition(() => released);
  return { city: input.city, forecast: 'snow' };
}

export interface ToolResultView {
  status: string;
  blocks: Array<{ type: string; text?: string; json?: unknown; format?: string }>;
}

export interface NexusAgentResult {
  reply: string;
  stopReason: string;
  toolNames: string[];
  toolSpecs: Record<string, unknown>;
  toolResults: ToolResultView[];
}

/**
 * Runs an agent with a NexusMCPServer and returns its reply, its tool names and specs, and the
 * result of each tool call. With `cancelOnSignal`, the `cancelAgent` signal calls `agent.cancel()`.
 */
export async function nexusMcpAgent(
  server: NexusMCPServerOptions,
  prompt: string,
  cancelOnSignal = false
): Promise<NexusAgentResult> {
  const agent = new TemporalAgent({ model: 'test', printer: false, tools: [new NexusMCPServer(server)] });
  if (cancelOnSignal) setHandler(cancelAgent, () => agent.cancel());
  const toolResults: ToolResultView[] = [];
  agent.addHook(AfterToolCallEvent, (event) => {
    toolResults.push({
      status: event.result.status,
      blocks: event.result.content.map((block) => {
        if (block.type === 'textBlock') return { type: block.type, text: block.text };
        if (block.type === 'jsonBlock') return { type: block.type, json: block.json };
        if (block.type === 'imageBlock') return { type: block.type, format: block.format };
        return { type: block.type };
      }),
    });
  });
  const result = await agent.invoke(prompt);
  const tools = agent.toolRegistry.list();
  return {
    reply: result.toString(),
    stopReason: result.stopReason,
    toolNames: tools.map((tool) => tool.name).sort(),
    toolSpecs: Object.fromEntries(tools.map((tool) => [tool.name, JSON.parse(JSON.stringify(tool.toolSpec))])),
    toolResults,
  };
}

/** Lists the tools of a NexusMCPServer built from options that only Workflow code can make. */
export async function nexusMcpListTools(
  server: NexusMCPServerOptions,
  variant: 'plain' | 'getters' | 'eventGroups' | 'lookalike' | 'filters'
): Promise<string[]> {
  let nexusServer: NexusMCPServer;
  if (variant === 'getters') {
    class GetterOptions {
      get service(): string {
        return server.service;
      }
      get endpoint(): string {
        return server.endpoint;
      }
    }
    nexusServer = new NexusMCPServer(new GetterOptions());
  } else if (variant === 'eventGroups') {
    const eventGroups: EventGroupMarker[] = [createEventGroup('weather tools')];
    nexusServer = new NexusMCPServer({ ...server, nexusOperationOptions: { eventGroups } });
    eventGroups.push('not a marker' as unknown as EventGroupMarker);
  } else if (variant === 'lookalike') {
    const lookalike = { withScope: async <T>(fn: () => Promise<T>) => await fn() } as unknown as EventGroupMarker;
    nexusServer = new NexusMCPServer({ ...server, nexusOperationOptions: { eventGroups: [lookalike] } });
  } else if (variant === 'filters') {
    nexusServer = new NexusMCPServer({
      ...server,
      prefix: 'weather',
      toolFilters: { allowed: [/get/, 'slowForecast'], rejected: [(tool) => tool.name === 'weather_slowForecast'] },
    });
  } else {
    nexusServer = new NexusMCPServer(server);
  }
  return (await nexusServer.listTools()).map((tool) => tool.name).sort();
}

/** The sandbox's `atob` and `btoa`, by function name, in a Workflow that constructs no NexusMCPServer. */
export async function sandboxBase64Probe(): Promise<{ atob: string | null; btoa: string | null }> {
  const name = (fn: unknown): string | null => (typeof fn === 'function' ? fn.name : null);
  return { atob: name(globalThis.atob), btoa: name(globalThis.btoa) };
}
