// Strands' modules need the Workflow polyfills when they load, as in the package index.
// eslint-disable-next-line import/no-unassigned-import
import './load-polyfills';

import { McpClient } from '@strands-agents/sdk';
import type { JSONValue, McpCallToolOptions, McpListToolsOptions, McpToolFilters } from '@strands-agents/sdk';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import { ApplicationFailure } from '@temporalio/common';
import { msToNumber } from '@temporalio/common/lib/time';
import { NexusMCPClient, type NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';
import {
  CancellationScope,
  inWorkflowContext,
  isCancellation,
  NexusOperationCancellationType,
  type EventGroupMarker,
} from '@temporalio/workflow';
import { eventGroupMarkersToProto } from '@temporalio/workflow/lib/event-groups';
import { decodeBase64, encodeBase64 } from './base64';
import { normalized, rejection } from './temporal-mcp-client';

export type { NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';

/** Error type for an option that {@link NexusMCPServer} refuses. */
export const MCP_UNSUPPORTED_OPTION_TYPE = 'MCPUnsupportedOption';

// list_tools is a synchronous operation, so startToCloseTimeout does not bound it. This default
// applies when the options set no scheduleToCloseTimeout.
const LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT = '1 minute';
// The Nexus operation that returns the tools. It is not a tool.
const LIST_TOOLS_OPERATION = 'list_tools';

const OPTION_KEYS = ['service', 'endpoint', 'nexusOperationOptions', 'prefix', 'toolFilters'] as const;

// McpClient needs a transport. NexusMCPServer never connects, so nothing is sent.
const STUB_TRANSPORT: Transport = {
  async start() {
    // No-op.
  },
  async send() {
    // No-op.
  },
  async close() {
    // No-op.
  },
};

/** Options for {@link NexusMCPServer}. */
export interface NexusMCPServerOptions {
  /** The Nexus service name. */
  service: string;
  /** The Nexus endpoint name. */
  endpoint: string;
  /**
   * Options for every Nexus operation of the server: timeouts, cancellation type, summary and
   * event groups. If they set neither `scheduleToCloseTimeout` nor `startToCloseTimeout`, each
   * operation gets a one-minute `scheduleToCloseTimeout`. `list_tools` gets a one-minute
   * `scheduleToCloseTimeout` when they set none. Without `summary`, each tool call uses the tool
   * name the agent sees, with its prefix, as its summary.
   */
  nexusOperationOptions?: NexusOperationOptions;
  /** Prefix for the agent's tool names, applied as `{prefix}_{name}`, as on Strands' `McpClient`. */
  prefix?: string;
  /**
   * Which of the server's tools the agent gets, as on Strands' `McpClient`. A callback filter runs
   * in the Workflow, so it must be deterministic.
   */
  toolFilters?: McpToolFilters;
}

/** The options that {@link NexusMCPServer.callTool} passes through `McpClient.callTool`. */
interface ToolCallOptions extends McpCallToolOptions {
  /** The tool name the agent sees, which a prefix changes. */
  agentToolName?: string;
}

/** The two MCP SDK client calls that Strands' `McpClient` makes to list and call tools. */
interface ToolCalls {
  listTools(params?: unknown): Promise<{ tools: unknown[] }>;
  callTool(
    params: { name: string; arguments?: Record<string, unknown> },
    resultSchema?: unknown,
    options?: ToolCallOptions
  ): Promise<unknown>;
}

/**
 * A Strands MCP client whose tools are the operations of a Nexus service.
 *
 * Construct it in Workflow code and pass it in an agent's `tools`. Nothing is registered on the
 * Worker. The agent lists the tools once, when it initializes, as for a Strands `McpClient`: this
 * runs the service's `list_tools` operation. Each tool call runs the Nexus operation with the
 * tool's name. The Workflow waits for each operation durably, so a long-running tool holds no
 * Worker slot.
 *
 * Strands' own `McpClient` code applies `prefix` and `toolFilters` and builds the tools, and its
 * `McpTool` maps each result to content blocks, images included. Cancelling the Workflow, or
 * `agent.cancel()` during a tool call, cancels the operation as its `cancellationType` defines.
 *
 * Use one instance per Workflow execution.
 */
export class NexusMCPServer extends McpClient {
  private readonly nexus: NexusMCPClient;
  private readonly service: string;
  private readonly listToolsOptions: NexusOperationOptions | undefined;
  private readonly summaryDefault: boolean;

  /**
   * @throws ApplicationFailure of type `MCPUnsupportedOption` if options is not an object or has
   *   a key that is not in {@link NexusMCPServerOptions}, `service` or `endpoint` is empty,
   *   `prefix` is not a string, `toolFilters` is not an object of matcher arrays, or
   *   `nexusOperationOptions` is not an object or has an unknown key or a bad value: a timeout
   *   that is negative or not a duration, a `summary` that is not a string, an unknown
   *   `cancellationType`, or `eventGroups` that is not an array of markers from
   *   `createEventGroup()`. The failure is non-retryable, so it fails the Workflow instead of
   *   retrying the Workflow Task.
   */
  constructor(options: NexusMCPServerOptions) {
    const checked = checkOptions(options);
    installBase64();
    // Strands adds trace context to the tool arguments as MCP `_meta`. A Nexus operation has no
    // place for it, so the instrumentation is off.
    super({
      transport: STUB_TRANSPORT,
      disableMcpInstrumentation: true,
      ...(checked.prefix !== undefined && { prefix: checked.prefix }),
      ...(checked.toolFilters !== undefined && { toolFilters: checked.toolFilters }),
    });
    this.nexus = refuseTypeError(
      () =>
        new NexusMCPClient({
          service: checked.service,
          endpoint: checked.endpoint,
          nexusOperationOptions: checked.nexusOperationOptions,
        })
    );
    this.service = checked.service;
    this.summaryDefault = checked.nexusOperationOptions?.summary == null;
    this.listToolsOptions =
      checked.nexusOperationOptions?.scheduleToCloseTimeout == null
        ? { scheduleToCloseTimeout: LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT }
        : undefined;
    // McpClient.listTools and McpClient.callTool make these two calls on the MCP SDK client that
    // its public `client` getter returns. Answering them here lets Strands' own code build and run
    // the tools.
    const calls = this.client as unknown as ToolCalls;
    calls.listTools = async () => ({ tools: await this.listToolDefinitions() });
    calls.callTool = async (params, _resultSchema, callOptions) =>
      await runAbortable(callOptions?.signal, () =>
        this.nexus.callTool(params.name, params.arguments, this.callOptions(callOptions?.agentToolName ?? params.name))
      );
  }

  /**
   * Call a tool with Strands' `McpClient.callTool`, which passes options through to the MCP SDK
   * client call. The options carry the tool name the agent sees, for the default summary.
   */
  override async callTool(
    tool: Parameters<McpClient['callTool']>[0],
    args: JSONValue,
    options?: McpCallToolOptions
  ): Promise<JSONValue> {
    const withName: ToolCallOptions = { ...options, agentToolName: tool.name };
    return await super.callTool(tool, args, withName);
  }

  /** Nexus operations need no connection. */
  override async connect(): Promise<void> {
    // No-op.
  }

  /** Nexus operations need no connection. */
  override async disconnect(): Promise<void> {
    // No-op.
  }

  /**
   * List the tools with Strands' `McpClient.listTools`, and check the names the agent gets.
   *
   * @throws ApplicationFailure, non-retryable, if the service returns an invalid tool list, or a
   *   name that Strands' tool registry refuses. The registry would throw an error that fails the
   *   Workflow Task, and each retry would read the same list.
   */
  override async listTools(options?: McpListToolsOptions): ReturnType<McpClient['listTools']> {
    const tools = await super.listTools(options);
    const seen = new Map<string, string>();
    for (const { name } of tools) {
      const refused = rejection(name);
      if (refused !== undefined) throw this.invalidList(`${refused}, got "${name}"`);
      const other = seen.get(normalized(name));
      if (other !== undefined) throw this.invalidList(`tool names "${other}" and "${name}" differ only by '-' or '_'`);
      seen.set(normalized(name), name);
    }
    return tools;
  }

  private async listToolDefinitions(): Promise<unknown[]> {
    // NexusMCPClient checks each name and that each input schema is an object schema.
    const tools = await this.nexus.listTools(this.listToolsOptions);
    const error = tools.map(toolDefinitionError).find((message) => message !== undefined);
    if (error !== undefined) throw this.invalidList(error);
    return tools;
  }

  private callOptions(name: string): NexusOperationOptions | undefined {
    // The tool name the agent sees is the default summary, as for Activity-backed MCP tools.
    return this.summaryDefault ? { summary: name } : undefined;
  }

  private invalidList(reason: string): ApplicationFailure {
    return ApplicationFailure.create({
      message: `Nexus service "${this.service}" returned an invalid tool list: ${reason}`,
      type: 'MCPError',
      nonRetryable: true,
    });
  }
}

/**
 * Install atob and btoa in this Workflow when the sandbox has neither, as in SDK 1.24.0.
 * NexusMCPClient checks base64 content with zod, which calls atob, and Strands encodes image bytes
 * for the model activity with btoa. Both look the globals up at call time. The Worker keeps globals
 * per Workflow, so Workflows that never construct a NexusMCPServer keep the globals they had. A
 * Worker on a newer SDK supplies them, and its versions are kept.
 */
function installBase64(): void {
  if (!inWorkflowContext()) return;
  if (typeof globalThis.atob === 'undefined') globalThis.atob = decodeBase64;
  if (typeof globalThis.btoa === 'undefined') globalThis.btoa = encodeBase64;
}

interface CheckedOptions {
  service: string;
  endpoint: string;
  nexusOperationOptions: NexusOperationOptions | undefined;
  prefix: string | undefined;
  toolFilters: McpToolFilters | undefined;
}

/**
 * Check options and read each field once. Reading the fields, not spreading the object, keeps the
 * getters of a class instance.
 */
function checkOptions(options: NexusMCPServerOptions): CheckedOptions {
  if (!isObject(options)) throw unsupportedOption('NexusMCPServer options must be an object');
  const allowed: readonly string[] = OPTION_KEYS;
  const unknown = Object.keys(options)
    .filter((key) => !allowed.includes(key))
    .sort();
  if (unknown.length > 0) {
    throw unsupportedOption(`NexusMCPServer does not support these options: ${unknown.join(', ')}`);
  }
  const { service, endpoint, prefix, toolFilters } = options;
  if (typeof service !== 'string' || typeof endpoint !== 'string') {
    throw unsupportedOption('service and endpoint must be strings');
  }
  if (prefix !== undefined && typeof prefix !== 'string') throw unsupportedOption('prefix must be a string');
  if (toolFilters !== undefined) {
    const error = toolFiltersError(toolFilters);
    if (error !== undefined) throw unsupportedOption(error);
  }
  return {
    service,
    endpoint,
    nexusOperationOptions: prepareOptions(options.nexusOperationOptions),
    prefix,
    toolFilters,
  };
}

function toolFiltersError(filters: unknown): string | undefined {
  if (!isObject(filters)) return 'toolFilters must be an object';
  const { allowed, rejected } = filters as McpToolFilters;
  for (const [key, matchers] of [
    ['allowed', allowed],
    ['rejected', rejected],
  ] as const) {
    if (matchers === undefined) continue;
    const valid =
      Array.isArray(matchers) &&
      matchers.every((m) => typeof m === 'string' || typeof m === 'function' || m instanceof RegExp);
    if (!valid) return `toolFilters.${key} must be an array of strings, RegExps or functions`;
  }
  return undefined;
}

/** Run fn and cancel it when signal aborts. Strands' MCP client aborts its request the same way. */
function runAbortable<T>(signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> {
  return signal === undefined ? fn() : cancelOnAbort(signal, fn);
}

async function cancelOnAbort<T>(signal: AbortSignal, fn: () => Promise<T>): Promise<T> {
  if (signal.aborted) throw signal.reason;
  const scope = new CancellationScope();
  const onAbort = (): void => scope.cancel();
  signal.addEventListener('abort', onAbort, { once: true });
  try {
    return await scope.run(fn);
  } catch (err) {
    // Strands' McpTool turns the error into an error result for the model.
    if (signal.aborted && isCancellation(err)) throw signal.reason;
    throw err;
  } finally {
    signal.removeEventListener('abort', onAbort);
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Return why a tool has an invalid value in a field that Strands reads, or undefined.
 * NexusMCPClient checks only the name and the input schema type. Other JSON Schema keywords are
 * left as they are.
 */
function toolDefinitionError(tool: unknown): string | undefined {
  const { name, description, annotations, inputSchema, outputSchema } = tool as Record<string, unknown> & {
    inputSchema: Record<string, unknown>;
  };
  // The service's own list_tools operation has this name, so such a tool could never run.
  if (name === LIST_TOOLS_OPERATION) return 'tool name "list_tools" is reserved';
  const label = `tool "${String(name)}"`;
  if (description != null && typeof description !== 'string') return `${label} has a description that is not a string`;
  if (annotations !== undefined && !isObject(annotations)) return `${label} has annotations that are not an object`;
  if (outputSchema !== undefined && !isObject(outputSchema)) return `${label} has an output schema that is not an object`;
  if (inputSchema.properties !== undefined && !isObject(inputSchema.properties)) {
    return `${label} has input schema properties that are not an object`;
  }
  const required = inputSchema.required;
  if (required !== undefined && !(Array.isArray(required) && required.every((key) => typeof key === 'string'))) {
    return `${label} has an input schema required list that is not an array of strings`;
  }
  return undefined;
}

const TIMEOUT_KEYS = ['scheduleToCloseTimeout', 'scheduleToStartTimeout', 'startToCloseTimeout'] as const;
const CANCELLATION_TYPES: readonly unknown[] = Object.values(NexusOperationCancellationType);

/**
 * Check options and return a copy without zero timeouts.
 *
 * The copy includes the event group list, so a later change to the caller's objects has no
 * effect. Temporal treats a zero timeout as unset, so the copy leaves it out, and the one-minute
 * defaults apply as when the timeout is not set.
 *
 * @throws ApplicationFailure of type `MCPUnsupportedOption` if options is set and is not an
 *   object, or has a bad value.
 */
function prepareOptions(options: NexusOperationOptions | undefined): NexusOperationOptions | undefined {
  if (options === undefined) return undefined;
  if (!isObject(options)) throw unsupportedOption('nexusOperationOptions must be an object');
  const copy = { ...options };
  if (Array.isArray(copy.eventGroups)) copy.eventGroups = [...copy.eventGroups];
  const error = nexusOperationOptionsError(copy);
  if (error) throw unsupportedOption(error);
  for (const key of TIMEOUT_KEYS) {
    if (copy[key] != null && msToNumber(copy[key]) === 0) delete copy[key];
  }
  return copy;
}

/** Describe value for an error message without calling its own methods, which can throw. */
function describe(value: unknown): string {
  return typeof value === 'string' || typeof value === 'number' ? JSON.stringify(value) : typeof value;
}

function unsupportedOption(message: string): ApplicationFailure {
  return ApplicationFailure.create({ message, type: MCP_UNSUPPORTED_OPTION_TYPE, nonRetryable: true });
}

/**
 * Return why options has a bad value, or undefined. NexusMCPClient checks only the keys. The SDK
 * checks the values when it schedules the operation, and the server rejects a negative timeout.
 * Both fail the Workflow Task, and each retry fails the same way.
 */
function nexusOperationOptionsError(options: NexusOperationOptions): string | undefined {
  for (const key of TIMEOUT_KEYS) {
    const value = options[key];
    if (value === undefined) continue;
    let millis: number;
    try {
      millis = msToNumber(value);
    } catch {
      millis = NaN;
    }
    if (!Number.isFinite(millis) || millis < 0) {
      return `${key} must be a duration that is not negative, got ${describe(value)}`;
    }
  }
  if (options.summary !== undefined && typeof options.summary !== 'string') {
    return 'summary must be a string';
  }
  if (options.cancellationType !== undefined && !CANCELLATION_TYPES.includes(options.cancellationType)) {
    return `cancellationType must be one of ${CANCELLATION_TYPES.join(', ')}`;
  }
  if (options.eventGroups !== undefined && !isMarkerArray(options.eventGroups)) {
    return 'eventGroups must be an array of markers from createEventGroup()';
  }
  return undefined;
}

/**
 * Whether value is an array of markers from `createEventGroup()`. The SDK checks the markers'
 * class only when it schedules a command, and its marker class is not exported, so this runs the
 * SDK's own conversion.
 */
function isMarkerArray(value: unknown): boolean {
  if (!Array.isArray(value)) return false;
  try {
    eventGroupMarkersToProto(value as EventGroupMarker[]);
    return true;
  } catch {
    return false;
  }
}

/**
 * Run fn and turn a TypeError into a non-retryable failure. NexusMCPClient throws TypeError for
 * invalid options. In Workflow code, that fails the Workflow Task, and each retry fails the same way.
 */
function refuseTypeError<T>(fn: () => T): T {
  try {
    return fn();
  } catch (err) {
    if (err instanceof TypeError) {
      throw ApplicationFailure.create({ message: err.message, type: MCP_UNSUPPORTED_OPTION_TYPE, nonRetryable: true });
    }
    throw err;
  }
}
