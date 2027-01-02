import {
  invalidateServerToolsCache,
  type CallToolResult,
  type CallToolResultContent,
  type MCPCallToolOptions,
  type MCPServer,
  type MCPToolCustomDataExtractor,
  type MCPToolErrorFunction,
  type MCPToolFilterCallable,
  type MCPToolFilterStatic,
  type MCPToolMetaResolver,
  type ToolInputGuardrailDefinition,
  type ToolOutputGuardrailDefinition,
} from '@openai/agents-core';
import { ApplicationFailure } from '@temporalio/common';
import { msToNumber } from '@temporalio/common/lib/time';
import { NexusMCPClient, type NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';
import { CancellationScope, isCancellation, NexusOperationCancellationType } from '@temporalio/workflow';
import { eventGroupMarkersToProto } from '@temporalio/workflow/lib/event-groups';
import { MCP_UNSUPPORTED_OPTION_TYPE } from '../common/mcp-types.js';

type MCPTool = Awaited<ReturnType<MCPServer['listTools']>>[number];

// list_tools is a synchronous operation, so startToCloseTimeout does not bound it. This default
// applies when the options set no scheduleToCloseTimeout.
const LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT = '1 minute';
// The Nexus operation that returns the tools. It is not a tool.
const LIST_TOOLS_OPERATION = 'list_tools';

/** Options for {@link NexusMCPServer}. */
export interface NexusMCPServerOptions {
  /** The Nexus service name. */
  service: string;
  /** The Nexus endpoint name. */
  endpoint: string;
  /**
   * The server name the agent sees, for example in a tool filter. The agent caches tool lists by
   * this name, so it must be unique in the Workflow. Defaults to `nexus: <endpoint>/<service>`.
   */
  name?: string;
  /**
   * Options for every Nexus operation of the server: timeouts, cancellation type, summary and
   * event groups. If they set neither `scheduleToCloseTimeout` nor `startToCloseTimeout`, each
   * operation gets a one-minute `scheduleToCloseTimeout`. `list_tools` gets a one-minute
   * `scheduleToCloseTimeout` when they set none.
   */
  nexusOperationOptions?: NexusOperationOptions;
  /** Cache the tool list in Workflow state. Defaults to `true`. */
  cacheToolsList?: boolean;
  /**
   * Tool filter the agent applies in the Workflow each time it lists tools, as for a native MCP
   * server. A callable filter must be deterministic.
   */
  toolFilter?: MCPToolFilterCallable | MCPToolFilterStatic;
  /** Give the model the tool's `structuredContent` instead of its content, when it has one. */
  useStructuredContent?: boolean;
  /** Turns a tool error into the message the model gets, as on a native MCP server. */
  errorFunction?: MCPToolErrorFunction | null;
  /** Guardrails that run before each tool call of the server. */
  toolInputGuardrails?: ToolInputGuardrailDefinition<any>[];
  /** Guardrails that run after each tool call of the server. */
  toolOutputGuardrails?: ToolOutputGuardrailDefinition<any>[];
  /** Builds SDK-only custom data for each tool output item. */
  customDataExtractor?: MCPToolCustomDataExtractor;
}

/**
 * An MCP server whose tools are the operations of a Nexus service.
 *
 * Construct it in Workflow code and pass it to an agent's `mcpServers`. Nothing is registered on
 * the Worker. `listTools` runs the service's `list_tools` operation, and each tool call runs the
 * Nexus operation with the tool's name. The Workflow waits for each operation durably, so a
 * long-running tool holds no Worker slot. Cancelling the Workflow cancels the operation.
 *
 * When the agent aborts a tool call, for example because a parallel tool call failed, the
 * operation is cancelled.
 *
 * Tool inputs and results are recorded in Workflow History. Request metadata (`_meta`), and so a
 * `toolMetaResolver`, is refused.
 *
 * Use one server per Workflow execution.
 */
export class NexusMCPServer implements MCPServer {
  readonly name: string;
  /** Whether the server and the agent cache the tool list. Read on each listing. */
  cacheToolsList: boolean;
  toolFilter?: MCPToolFilterCallable | MCPToolFilterStatic;
  useStructuredContent?: boolean;
  errorFunction?: MCPToolErrorFunction | null;
  toolInputGuardrails?: ToolInputGuardrailDefinition<any>[];
  toolOutputGuardrails?: ToolOutputGuardrailDefinition<any>[];
  customDataExtractor?: MCPToolCustomDataExtractor;

  private readonly client: NexusMCPClient;
  private readonly listToolsOptions: NexusOperationOptions | undefined;
  private readonly service: string;
  private cachedTools: MCPTool[] | undefined;
  // Counts cache invalidations. A listing that started before an invalidation must not fill the
  // cache, as on a native server.
  private toolsGeneration = 0;

  /**
   * @throws ApplicationFailure of type `MCPUnsupportedOption` if `service` or `endpoint` is
   *   empty, options has a `toolMetaResolver`, `nexusOperationOptions` is set and is not an object, or `nexusOperationOptions` has an unknown key or a bad value: a timeout that is
   *   negative or not a duration, a `summary` that is not a string, an unknown
   *   `cancellationType`, or `eventGroups` that is not an array of markers from `createEventGroup()`. The failure is non-retryable, so it
   *   fails the Workflow instead of retrying the Workflow Task.
   */
  constructor(options: NexusMCPServerOptions) {
    const nexusOperationOptions = prepareOptions(options.nexusOperationOptions);
    this.client = refuseTypeError(
      () => new NexusMCPClient({ service: options.service, endpoint: options.endpoint, nexusOperationOptions })
    );
    // agents-core caches tool lists by server name, so the default name includes the endpoint, as
    // a native server's default name includes its URL or command.
    this.name = options.name || `nexus: ${options.endpoint}/${options.service}`;
    // Native MCP server options can carry a resolver. The setter refuses it.
    this.toolMetaResolver = (options as { toolMetaResolver?: MCPToolMetaResolver }).toolMetaResolver;
    this.toolFilter = options.toolFilter;
    this.useStructuredContent = options.useStructuredContent;
    // The agent reads these from the server and runs them in Workflow code.
    this.errorFunction = options.errorFunction;
    this.toolInputGuardrails = options.toolInputGuardrails;
    this.toolOutputGuardrails = options.toolOutputGuardrails;
    this.customDataExtractor = options.customDataExtractor;
    this.service = options.service;
    this.cacheToolsList = options.cacheToolsList ?? true;
    this.listToolsOptions =
      nexusOperationOptions?.scheduleToCloseTimeout == null
        ? { scheduleToCloseTimeout: LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT }
        : undefined;
  }

  /**
   * Refuses a resolver. Nexus operations carry no MCP `_meta`. The setter throws when the resolver
   * is assigned, because a refusal at tool-call time reaches the model as a tool error, and the
   * agent skips `listTools()` when it has the tool list cached.
   *
   * @throws ApplicationFailure of type `MCPUnsupportedOption` for any value except `undefined`.
   */
  get toolMetaResolver(): MCPToolMetaResolver | undefined {
    return undefined;
  }

  set toolMetaResolver(resolver: MCPToolMetaResolver | undefined) {
    if (resolver !== undefined) {
      throw ApplicationFailure.create({
        message: `Nexus MCP server '${this.name}' does not support a toolMetaResolver`,
        type: MCP_UNSUPPORTED_OPTION_TYPE,
        nonRetryable: true,
      });
    }
  }

  /** Nexus operations need no connection. Clears the tool caches, as a native server does. */
  async connect(): Promise<void> {
    await this.invalidateToolsCache();
  }

  /** Clears the tool caches, as a native server does. */
  async close(): Promise<void> {
    await this.invalidateToolsCache();
  }

  async listTools(): Promise<MCPTool[]> {
    // Callers get a copy, so a change to the returned list does not change the cache, as on a
    // native server.
    // The current cacheToolsList value applies to each listing, as on a native server.
    if (this.cacheToolsList && this.cachedTools) {
      return copyTools(this.cachedTools);
    }
    const generation = this.toolsGeneration;
    // NexusMCPClient checks the fields that the agent reads: name and an object input schema.
    const tools = (await this.client.listTools(this.listToolsOptions)) as MCPTool[];
    if (generation !== this.toolsGeneration) {
      // A native server throws the same message. The failure is non-retryable, because a plain
      // Error fails the Workflow Task, and each retry fails the same way.
      throw ApplicationFailure.create({
        message: 'MCP tool listing became stale before it completed.',
        type: 'MCPError',
        nonRetryable: true,
      });
    }
    const error = tools.map(toolDefinitionError).find((message) => message !== undefined);
    if (error) {
      // The agent sends these fields to the model. An invalid value would fail the model request.
      throw ApplicationFailure.create({
        message: `Nexus service "${this.service}" returned an invalid tool list: ${error}`,
        type: 'MCPError',
        nonRetryable: true,
      });
    }
    // A native server keeps the latest list even while cacheToolsList is false, so a later cache
    // read never returns an older list.
    this.cachedTools = copyTools(tools);
    return tools;
  }

  async callTool(
    toolName: string,
    args: Record<string, unknown> | null,
    meta?: Record<string, unknown> | null,
    options?: MCPCallToolOptions
  ): Promise<CallToolResultContent> {
    const result = await this.callToolResult(toolName, args, meta, options);
    return attachMetadata(result);
  }

  async callToolResult(
    toolName: string,
    args: Record<string, unknown> | null,
    meta?: Record<string, unknown> | null,
    options?: MCPCallToolOptions
  ): Promise<CallToolResult> {
    if (meta != null) {
      throw ApplicationFailure.create({
        message: `Nexus MCP server '${this.name}' does not support request metadata or a toolMetaResolver`,
        type: MCP_UNSUPPORTED_OPTION_TYPE,
        nonRetryable: true,
      });
    }
    // NexusMCPClient throws McpError for these names. In Workflow code, that fails the Workflow
    // Task, and each retry fails the same way.
    if (!toolName || toolName === LIST_TOOLS_OPERATION) {
      throw ApplicationFailure.create({ message: `Unknown tool "${toolName}"`, type: 'MCPError', nonRetryable: true });
    }
    const call = () => this.client.callTool(toolName, args ?? undefined) as Promise<CallToolResult>;
    return await runAbortable(options?.signal, call);
  }

  /** Clear the server's tool list and the agent's cached list for this server name. */
  async invalidateToolsCache(): Promise<void> {
    this.cachedTools = undefined;
    this.toolsGeneration += 1;
    // A native MCP server clears the agent's cache the same way.
    await invalidateServerToolsCache(this.name);
  }
}

/** Run fn and cancel it when signal aborts. A native MCP server aborts its request the same way. */
function runAbortable<T>(signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> {
  return signal === undefined ? fn() : cancelOnAbort(signal, fn);
}

async function cancelOnAbort<T>(signal: AbortSignal, fn: () => Promise<T>): Promise<T> {
  // The agent rethrows its signal's reason instead of passing it to the model as a tool error.
  if (signal.aborted) throw signal.reason;
  const scope = new CancellationScope();
  const onAbort = (): void => scope.cancel();
  signal.addEventListener('abort', onAbort, { once: true });
  try {
    return await scope.run(fn);
  } catch (err) {
    if (signal.aborted && isCancellation(err)) throw signal.reason;
    throw err;
  } finally {
    signal.removeEventListener('abort', onAbort);
  }
}

/**
 * Deep-copy a tool list. The list is JSON from a Nexus payload, so a JSON round trip copies it.
 * The Workflow sandbox has no structuredClone unless a plugin installs one.
 */
function copyTools(tools: MCPTool[]): MCPTool[] {
  return JSON.parse(JSON.stringify(tools)) as MCPTool[];
}

function isPlainObject(value: unknown): boolean {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Return why a tool has an invalid value in a field the agent reads, or undefined. NexusMCPClient
 * checks only the name and the input schema type. Other JSON Schema keywords are left as they are.
 */
function toolDefinitionError(tool: MCPTool): string | undefined {
  const { name, description, annotations, inputSchema } = tool as unknown as Record<string, unknown> & {
    inputSchema: Record<string, unknown>;
  };
  // callToolResult refuses this name, so such a tool could never run.
  if (name === LIST_TOOLS_OPERATION) {
    return 'tool name "list_tools" is reserved';
  }
  if (description !== undefined && typeof description !== 'string') {
    return `tool "${String(name)}" has a description that is not a string`;
  }
  if (annotations !== undefined && !isPlainObject(annotations)) {
    return `tool "${String(name)}" has annotations that are not an object`;
  }
  if (inputSchema.properties !== undefined && !isPlainObject(inputSchema.properties)) {
    return `tool "${String(name)}" has input schema properties that are not an object`;
  }
  const required = inputSchema.required;
  if (required !== undefined && !(Array.isArray(required) && required.every((key) => typeof key === 'string'))) {
    return `tool "${String(name)}" has an input schema required list that is not an array of strings`;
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
 * @throws ApplicationFailure of type `MCPUnsupportedOption` if options is set and is not an object, or
 *   has a bad value.
 */
function prepareOptions(options: NexusOperationOptions | undefined): NexusOperationOptions | undefined {
  if (options === undefined) return undefined;
  if (typeof options !== 'object' || options === null || Array.isArray(options)) {
    throw unsupportedOption('nexusOperationOptions must be an object');
  }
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
    eventGroupMarkersToProto(value as Parameters<typeof eventGroupMarkersToProto>[0]);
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

/**
 * Return the result's content with its `_meta`, `structuredContent` and `isError` as
 * non-enumerable properties. This is the shape a native agents-core MCP server returns from
 * `callTool`.
 */
function attachMetadata(result: CallToolResult): CallToolResultContent {
  const content = result.content as CallToolResultContent;
  for (const key of ['_meta', 'structuredContent', 'isError'] as const) {
    if (result[key] !== undefined) {
      Object.defineProperty(content, key, { value: result[key], enumerable: false, configurable: true });
    }
  }
  return content;
}
