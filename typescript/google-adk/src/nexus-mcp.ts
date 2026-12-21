/**
 * Nexus-backed MCP tools for ADK agents, for Workflow code.
 *
 * `NexusMCPToolset` is a `BaseToolset` whose tools are the operations of a
 * Nexus service built with the `@temporalio/nexus-mcp` helpers. It delegates to
 * `NexusMCPClient`, so each listing and each tool call is a Nexus operation of
 * the Workflow. The Worker registers nothing for it.
 *
 * This is a separate entry point, so Workflows that import only `./workflow`
 * do not bundle `@temporalio/nexus-mcp` and the MCP SDK types it imports.
 *
 * IMPORTANT: this module is part of the Workflow-sandbox import graph. It must
 * not import any worker-only module.
 *
 * @module
 */

// Side-effect imports, first, as in `./workflow`: they must run before any ADK code.
// eslint-disable-next-line import/no-unassigned-import
import './adk-uuid-resolution';
// eslint-disable-next-line import/no-unassigned-import
import './load-polyfills';

import {
  type BaseTool,
  BaseToolset,
  type Context,
  type MCPSessionManager,
  type MCPTool as AdkMCPTool,
  type ReadonlyContext,
  type RunAsyncToolRequest,
  type ToolPredicate,
} from '@google/adk';
import { ApplicationFailure } from '@temporalio/common';
import { msToNumber } from '@temporalio/common/lib/time';
import { NexusMCPClient, type NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';
import { inWorkflowContext, NexusOperationCancellationType, type EventGroupMarker } from '@temporalio/workflow';
import { eventGroupMarkersToProto } from '@temporalio/workflow/lib/event-groups';

import { underAbortSignal } from './abort';
import { decodeBase64 } from './base64';
import { gateOnConfirmation } from './confirmation';
import {
  MCP_ERROR_FAILURE_TYPE,
  MCP_TOOLSET_OUTSIDE_WORKFLOW_FAILURE_TYPE,
  UNSUPPORTED_FAILURE_TYPE,
} from './error-types';
import { evaluateMCPRequireConfirmation, type MCPRequireConfirmation } from './mcp';

export type { NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';

// ADK's `MCPTool` is on the `@google/adk/tools/mcp` subpath, not on the `common` surface the
// Workflow bundle pins `@google/adk` to. The bundle pins this subpath to the same per-file ESM
// build, so `MCPTool` extends the same `BaseTool` as the rest of the bundle. The subpath is in
// ADK's `exports` map, which the plugin's `moduleResolution` does not read, so the types come
// from the `@google/adk` typings, which declare the class too.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const { MCPTool } = require('@google/adk/tools/mcp') as { MCPTool: typeof AdkMCPTool };

type MCPToolDefinition = ConstructorParameters<typeof MCPTool>[0];
type CallToolResult = Awaited<ReturnType<NexusMCPClient['callTool']>>;

// The Nexus operation that returns the tools. It is not a tool.
const LIST_TOOLS_OPERATION = 'list_tools';
// list_tools is a synchronous operation, so startToCloseTimeout does not bound it. This default
// applies when the options set no scheduleToCloseTimeout.
const LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT = '1 minute';

/** Options for {@link NexusMCPToolset}. */
export interface NexusMCPToolsetOptions {
  /** The Nexus service name. */
  service: string;
  /** The Nexus endpoint name. */
  endpoint: string;
  /**
   * Options for every Nexus operation of the toolset: timeouts, cancellation type, summary and
   * event groups. If they set neither `scheduleToCloseTimeout` nor `startToCloseTimeout`, each
   * operation gets a one-minute `scheduleToCloseTimeout`. `list_tools` gets a one-minute
   * `scheduleToCloseTimeout` when they set none. A zero timeout counts as unset. Without
   * `summary`, each operation gets `adk.mcp <service>.<tool>` as its summary.
   */
  nexusOperationOptions?: NexusOperationOptions;
  /**
   * Restrict the advertised tools, as ADK's `MCPToolset` does: a list of (post-prefix) names, or
   * a `ToolPredicate`. A predicate runs in Workflow code and must be deterministic.
   */
  toolFilter?: ToolPredicate | string[];
  /** Prefix applied to advertised tool names, as ADK's `MCPToolset` does. */
  prefix?: string;
  /**
   * Gate the toolset's tools behind human approval, as for `TemporalMCPToolset`. The Nexus
   * operation is not started on the pass that raises the confirmation request, nor after a
   * rejection.
   */
  requireConfirmation?: MCPRequireConfirmation;
}

const OPTION_KEYS: ReadonlySet<string> = new Set<keyof NexusMCPToolsetOptions>([
  'service',
  'endpoint',
  'nexusOperationOptions',
  'toolFilter',
  'prefix',
  'requireConfirmation',
]);

/**
 * A `BaseToolset` whose tools are the operations of a Nexus-backed MCP server.
 *
 * Construct it in Workflow code and pass it in an agent's `tools`. Nothing is registered on the
 * Worker. `getTools` runs the service's `list_tools` operation on each call, as ADK's
 * `MCPToolset` lists the server's tools on each call. Each tool call runs the Nexus operation
 * that has the tool's name, and the Workflow waits for it durably. Workflow cancellation, or
 * ADK's abort signal, cancels the operation as its `cancellationType` defines.
 *
 * The tools are ADK's own `MCPTool`s, so the model sees the declaration ADK builds from the MCP
 * tool definition, and a call returns the MCP tool result as ADK's `MCPTool` does. A failed
 * operation returns a result with `isError` set.
 *
 * The toolset serves tools only. It has no `listResources` or `readResource`, and
 * `loadMcpResourceTool` refuses it.
 *
 * Use one toolset per Workflow execution.
 */
export class NexusMCPToolset extends BaseToolset {
  private readonly client: NexusMCPClient;
  private readonly service: string;
  private readonly operationOptions: NexusOperationOptions;
  private readonly requireConfirmation: MCPRequireConfirmation | undefined;

  /**
   * @throws ApplicationFailure of type `GoogleAdkUnsupported` if options has a key that
   *   {@link NexusMCPToolsetOptions} does not have, `service` or `endpoint` is empty or not a
   *   string, `toolFilter`, `prefix` or `requireConfirmation` has a bad type, or
   *   `nexusOperationOptions` is not an object or has an unknown key or a bad value: a timeout that
   *   is negative or not a duration, a `summary` that is not a string, an unknown
   *   `cancellationType`, or `eventGroups` that is not an array of markers from
   *   `createEventGroup()`. The failure is non-retryable, so it fails the Workflow instead of
   *   retrying the Workflow Task.
   */
  constructor(options: NexusMCPToolsetOptions) {
    const checked = checkOptions(options);
    super(checked.toolFilter ?? [], checked.prefix);
    installAtob();
    this.service = checked.service;
    this.operationOptions = checked.nexusOperationOptions;
    this.requireConfirmation = checked.requireConfirmation;
    this.client = refuseTypeError(
      () =>
        new NexusMCPClient({
          service: checked.service,
          endpoint: checked.endpoint,
          nexusOperationOptions: checked.nexusOperationOptions,
        })
    );
  }

  /**
   * Runs the `list_tools` operation and returns one tool per listed MCP tool, filtered and
   * prefixed as ADK's `MCPToolset` does.
   *
   * @throws ApplicationFailure of type `GoogleAdkMCPError` if the list has a tool named
   *   `list_tools`, or a tool that passes the filter has a definition ADK cannot turn into a
   *   declaration. `NexusMCPClient` refuses a list that is not a tool list, a tool without a
   *   name or input object schema, and a name listed twice, with an ApplicationFailure of type
   *   `Error`. Both are non-retryable.
   */
  override async getTools(context?: ReadonlyContext): Promise<BaseTool[]> {
    if (!inWorkflowContext()) {
      throw ApplicationFailure.create({
        message: `NexusMCPToolset('${this.service}').getTools() runs Nexus operations and works only in a Workflow.`,
        type: MCP_TOOLSET_OUTSIDE_WORKFLOW_FAILURE_TYPE,
        nonRetryable: true,
      });
    }
    const definitions = (await this.client.listTools(this.listToolsOptions())) as MCPToolDefinition[];
    // NexusMCPClient refuses to call this name, so such a tool could never run.
    if (definitions.some((definition) => definition.name === LIST_TOOLS_OPERATION)) {
      throw invalidToolList(this.service, 'tool name "list_tools" is reserved');
    }
    const tools = definitions.map((definition) => this.toTool(definition));
    // ADK's MCPToolset builds a declaration only for the tools that pass the filter, so only
    // those are checked.
    const selected = this.selectTools(tools, context);
    for (const tool of selected) {
      tool.checkDefinition();
    }
    return selected;
  }

  /** Apply the tool filter as ADK's `MCPToolset` does. */
  private selectTools(tools: NexusMCPTool[], context: ReadonlyContext | undefined): NexusMCPTool[] {
    const filter = this.toolFilter;
    if (!filter || (Array.isArray(filter) && filter.length === 0)) {
      return tools;
    }
    // ADK's MCPToolset applies a predicate only when it has a context.
    if (typeof filter === 'function' && context === undefined) {
      return tools;
    }
    return tools.filter((tool) => this.isToolSelected(tool, context as ReadonlyContext));
  }

  /** No-op: the toolset holds no MCP session. */
  override async close(): Promise<void> {}

  private listToolsOptions(): NexusOperationOptions {
    return {
      ...(this.operationOptions.scheduleToCloseTimeout == null && {
        scheduleToCloseTimeout: LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT,
      }),
      ...(this.operationOptions.summary == null && { summary: `adk.mcp ${this.service}.listTools` }),
    };
  }

  private toTool(definition: MCPToolDefinition): NexusMCPTool {
    // ADK's MCPToolset prefixes the name the same way and keeps the original for the call.
    const advertised = { ...definition, name: this.prefix ? `${this.prefix}_${definition.name}` : definition.name };
    return new NexusMCPTool(advertised, definition, this);
  }

  /** @internal */
  invalidToolList(reason: string): ApplicationFailure {
    return invalidToolList(this.service, reason);
  }

  /** @internal */
  checkToolConfirmation(toolName: string, args: Record<string, unknown>, toolContext?: Context): Promise<boolean> {
    return Promise.resolve(evaluateMCPRequireConfirmation(this.requireConfirmation, toolName, args, toolContext));
  }

  /** @internal */
  async callTool(toolName: string, args: Record<string, unknown>, signal: AbortSignal | undefined): Promise<unknown> {
    const options: NexusOperationOptions | undefined =
      this.operationOptions.summary == null ? { summary: `adk.mcp ${this.service}.${toolName}` } : undefined;
    // A failed operation returns a result with `isError` set.
    return await underAbortSignal(signal, (): Promise<CallToolResult> => this.client.callTool(toolName, args, options));
  }
}

/**
 * ADK's `MCPTool`, with the call routed to a Nexus operation. The declaration is the one
 * `MCPTool` builds from the MCP tool definition.
 */
class NexusMCPTool extends MCPTool {
  private readonly operation: string;

  constructor(
    advertised: MCPToolDefinition,
    private readonly definition: MCPToolDefinition,
    private readonly toolset: NexusMCPToolset
  ) {
    // runAsync below replaces the only use of the session manager.
    super(advertised, undefined as unknown as MCPSessionManager, definition.name);
    this.operation = definition.name;
  }

  /**
   * Fail if ADK cannot send this tool to the model. ADK builds the declaration on each model
   * turn. Building it here turns a schema ADK cannot convert into a failure at discovery.
   */
  checkDefinition(): void {
    const error = toolDefinitionError(this.definition);
    if (error !== undefined) {
      throw this.toolset.invalidToolList(error);
    }
    try {
      this._getDeclaration();
    } catch (err) {
      throw this.toolset.invalidToolList(`tool "${this.operation}": ${errorMessage(err)}`);
    }
  }

  override async checkRequireConfirmation(args: Record<string, unknown>, toolContext?: Context): Promise<boolean> {
    return this.toolset.checkToolConfirmation(this.name, args, toolContext);
  }

  override async runAsync(request: RunAsyncToolRequest): Promise<unknown> {
    if (await this.checkRequireConfirmation(request.args, request.toolContext)) {
      const gated = gateOnConfirmation(this.name, request.toolContext);
      if (gated !== undefined) return gated;
    }
    return this.toolset.callTool(this.operation, request.args, request.toolContext?.abortSignal);
  }
}

interface CheckedOptions {
  service: string;
  endpoint: string;
  nexusOperationOptions: NexusOperationOptions;
  toolFilter: ToolPredicate | string[] | undefined;
  prefix: string | undefined;
  requireConfirmation: MCPRequireConfirmation | undefined;
}

/**
 * Check options and return a copy. Each field is read once, so a getter cannot return a checked
 * value first and another value later.
 */
function checkOptions(options: NexusMCPToolsetOptions): CheckedOptions {
  if (!isObject(options)) {
    throw unsupportedOption('NexusMCPToolset options must be an object');
  }
  const unknown = Object.keys(options)
    .filter((key) => !OPTION_KEYS.has(key))
    .sort();
  if (unknown.length > 0) {
    throw unsupportedOption(`NexusMCPToolset does not support the options: ${unknown.join(', ')}`);
  }
  const { service, endpoint, nexusOperationOptions, toolFilter, prefix, requireConfirmation } = options;
  if (typeof service !== 'string' || !service.trim()) {
    throw unsupportedOption(`service must be a string that is not empty, got ${describe(service)}`);
  }
  if (typeof endpoint !== 'string' || !endpoint.trim()) {
    throw unsupportedOption(`endpoint must be a string that is not empty, got ${describe(endpoint)}`);
  }
  if (
    toolFilter !== undefined &&
    typeof toolFilter !== 'function' &&
    !(Array.isArray(toolFilter) && toolFilter.every((name) => typeof name === 'string'))
  ) {
    throw unsupportedOption('toolFilter must be an array of tool names or a ToolPredicate');
  }
  if (prefix !== undefined && typeof prefix !== 'string') {
    throw unsupportedOption(`prefix must be a string, got ${describe(prefix)}`);
  }
  if (
    requireConfirmation !== undefined &&
    typeof requireConfirmation !== 'boolean' &&
    typeof requireConfirmation !== 'function'
  ) {
    throw unsupportedOption('requireConfirmation must be a boolean or a function');
  }
  return {
    service,
    endpoint,
    nexusOperationOptions: prepareOperationOptions(nexusOperationOptions),
    toolFilter: Array.isArray(toolFilter) ? [...toolFilter] : toolFilter,
    prefix,
    requireConfirmation,
  };
}

const TIMEOUT_KEYS = ['scheduleToCloseTimeout', 'scheduleToStartTimeout', 'startToCloseTimeout'] as const;
const CANCELLATION_TYPES: readonly unknown[] = Object.values(NexusOperationCancellationType);

/**
 * Check Nexus operation options and return a copy without zero timeouts.
 *
 * The copy includes the event group list, so a later change to the caller's objects has no
 * effect. Temporal treats a zero timeout as unset, so the copy leaves it out, and the one-minute
 * defaults apply as when the timeout is not set. NexusMCPClient checks the keys.
 */
function prepareOperationOptions(options: NexusOperationOptions | undefined): NexusOperationOptions {
  if (options === undefined) return {};
  if (!isObject(options)) {
    throw unsupportedOption('nexusOperationOptions must be an object');
  }
  const copy: { -readonly [K in keyof NexusOperationOptions]: NexusOperationOptions[K] } = { ...options };
  if (Array.isArray(copy.eventGroups)) copy.eventGroups = [...copy.eventGroups];
  const error = operationOptionsError(copy);
  if (error) throw unsupportedOption(error);
  for (const key of TIMEOUT_KEYS) {
    if (copy[key] != null && msToNumber(copy[key]) === 0) delete copy[key];
  }
  return copy;
}

/**
 * Return why options has a bad value, or undefined. The SDK checks the values when it schedules
 * the operation, and the server rejects a negative timeout. Both fail the Workflow Task, and each
 * retry fails the same way.
 */
function operationOptionsError(options: NexusOperationOptions): string | undefined {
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
 * Return why a tool definition has a bad value in a field ADK reads, or undefined.
 * NexusMCPClient checks the name and that the input schema is an object schema.
 */
function toolDefinitionError(tool: MCPToolDefinition): string | undefined {
  const { name, description, inputSchema, outputSchema } = tool;
  if (description !== undefined && typeof description !== 'string') {
    return `tool "${name}" has a description that is not a string`;
  }
  if (inputSchema.properties !== undefined && !isObject(inputSchema.properties)) {
    return `tool "${name}" has input schema properties that are not an object`;
  }
  const required: unknown = inputSchema.required;
  if (required !== undefined && !(Array.isArray(required) && required.every((key) => typeof key === 'string'))) {
    return `tool "${name}" has an input schema required list that is not an array of strings`;
  }
  if (outputSchema !== undefined && !isObject(outputSchema)) {
    return `tool "${name}" has an output schema that is not an object`;
  }
  return undefined;
}

/**
 * Install `atob` in this Workflow when the sandbox has none. The MCP SDK's result schema, which
 * `NexusMCPClient` parses tool results with, checks base64 image and audio data with `atob`, and
 * without it every such result becomes a tool error. The SDK keeps globals per Workflow, so
 * Workflows that do not construct a toolset keep the sandbox's globals.
 */
function installAtob(): void {
  const globals = globalThis as Record<string, unknown>;
  if (inWorkflowContext() && typeof globals.atob === 'undefined') {
    globals.atob = decodeBase64;
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Describe value for an error message without calling its own methods, which can throw. */
function describe(value: unknown): string {
  return typeof value === 'string' || typeof value === 'number' ? JSON.stringify(value) : typeof value;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : describe(err);
}

function unsupportedOption(message: string): ApplicationFailure {
  return ApplicationFailure.create({ message, type: UNSUPPORTED_FAILURE_TYPE, nonRetryable: true });
}

function invalidToolList(service: string, reason: string): ApplicationFailure {
  return ApplicationFailure.create({
    message: `Nexus service "${service}" returned an invalid tool list: ${reason}`,
    type: MCP_ERROR_FAILURE_TYPE,
    nonRetryable: true,
  });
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
      throw ApplicationFailure.create({ message: err.message, type: UNSUPPORTED_FAILURE_TYPE, nonRetryable: true });
    }
    throw err;
  }
}
