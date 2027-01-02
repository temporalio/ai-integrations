import * as aiSdkMcp from '@ai-sdk/mcp';
import type { ToolSet } from 'ai';
import { ApplicationFailure } from '@temporalio/common';
import { msToNumber } from '@temporalio/common/lib/time';
import { NexusMCPClient, type NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';
import { NexusOperationCancellationType } from '@temporalio/workflow';
import { eventGroupMarkersToProto } from '@temporalio/workflow/lib/event-groups';
import { runAbortable } from './provider.js';

export type { NexusOperationOptions } from '@temporalio/nexus-mcp/workflow';

// createMCPTools exists in @ai-sdk/mcp 2.0.105 and later. The peer range allows older versions for
// users who do not use NexusMCPServer, so the constructor checks for it.
const createMCPTools = (aiSdkMcp as { createMCPTools?: typeof aiSdkMcp.createMCPTools }).createMCPTools;

// list_tools is a synchronous operation, and startToCloseTimeout applies only to
// asynchronous operations. Without a schedule-to-close timeout, options that set only
// startToCloseTimeout leave list_tools without a deadline.
const LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT = '1 minute';

/**
 * Options for {@link NexusMCPServer}.
 */
export interface NexusMCPServerOptions {
  /** The Nexus service name. */
  readonly service: string;
  /** The Nexus endpoint name. */
  readonly endpoint: string;
  /**
   * Options for every Nexus operation of the server. If neither `scheduleToCloseTimeout` nor
   * `startToCloseTimeout` is set, each operation gets a one-minute `scheduleToCloseTimeout`.
   * `list_tools` gets one whenever `scheduleToCloseTimeout` is not set. Without `summary`,
   * each tool call uses the tool name as its summary.
   */
  readonly nexusOperationOptions?: NexusOperationOptions;
}

/**
 * MCP tools served by a Nexus service, for Workflow code.
 *
 * `tools()` runs the `list_tools` operation of the service and returns AI SDK tools. Each
 * tool call runs the Nexus operation that has the tool name. The Workflow waits for each
 * operation durably, so a long-running tool needs no polling. Workflow cancellation, or an
 * aborted `abortSignal`, cancels the operation. Nothing is registered on the Worker.
 *
 * Use one instance per Workflow execution.
 */
export class NexusMCPServer {
  private readonly client: NexusMCPClient;
  private readonly operationOptions: NexusOperationOptions;

  /**
   * @throws ApplicationFailure of type `MCPUnsupportedOption` if service or endpoint is
   *   empty, if `nexusOperationOptions` is set and is not an object, if `@ai-sdk/mcp` is older
   *   than 2.0.105, or if `nexusOperationOptions` has an unknown key or a bad value: a timeout that
   *   is negative or not a duration, a `summary` that is not a string, an unknown
   *   `cancellationType`, or `eventGroups` that is not an array of markers from
   *   `createEventGroup()`. It is non-retryable, so it
   *   fails the Workflow instead of retrying the Workflow task.
   */
  constructor(readonly options: NexusMCPServerOptions) {
    if (createMCPTools === undefined) {
      throw unsupportedOption('NexusMCPServer needs @ai-sdk/mcp 2.0.105 or later, which has createMCPTools');
    }
    this.operationOptions = prepareOptions(options.nexusOperationOptions);
    try {
      // Read each field, because a spread drops getters of a class instance.
      this.client = new NexusMCPClient({
        service: options.service,
        endpoint: options.endpoint,
        nexusOperationOptions: this.operationOptions,
      });
    } catch (err) {
      throw toWorkflowFailure(err);
    }
  }

  async tools(): Promise<ToolSet> {
    const listToolsOptions: NexusOperationOptions =
      this.operationOptions.scheduleToCloseTimeout == null
        ? { scheduleToCloseTimeout: LIST_TOOLS_SCHEDULE_TO_CLOSE_TIMEOUT }
        : {};
    const definitions = await this.client.listTools(listToolsOptions);
    // The client refuses to call a tool named list_tools, so such a tool could never run.
    if (definitions.some((tool) => tool.name === LIST_TOOLS_OPERATION)) {
      throw ApplicationFailure.create({
        message: `Invalid tool list from Nexus service "${this.options.service}": tool name "list_tools" is reserved`,
        type: 'MCPError',
        nonRetryable: true,
      });
    }
    // createMCPTools builds the tools as the AI SDK MCP client does: schema, title, metadata and
    // toModelOutput, which gives the model the result's content parts. It adds no execute.
    let tools: ReturnType<typeof aiSdkMcp.createMCPTools>;
    try {
      tools = createMCPTools!(definitions);
    } catch (err) {
      // In Workflow code, an uncaught error fails the Workflow task, and each retry fails the
      // same way.
      throw ApplicationFailure.create({
        message: `Invalid tool list from Nexus service "${this.options.service}": ${(err as Error).message}`,
        type: 'MCPError',
        nonRetryable: true,
        cause: err as Error,
      });
    }
    return Object.fromEntries(
      Object.entries(tools).map(([name, tool]) => [
        name,
        {
          ...tool,
          execute: async (input: unknown, options?: { abortSignal?: AbortSignal }) =>
            await runAbortable(options?.abortSignal, () => this.callTool(name, input as Record<string, unknown> | undefined)),
        },
      ])
    ) as ToolSet;
  }

  private async callTool(name: string, input: Record<string, unknown> | undefined): Promise<unknown> {
    // The tool name is the default summary, as for Activity-backed MCP tools.
    const options: NexusOperationOptions | undefined =
      this.operationOptions.summary == null ? { summary: name } : undefined;
    try {
      // A failed operation returns a result with `isError` set, as the AI SDK MCP client does.
      return await this.client.callTool(name, input, options);
    } catch (err) {
      throw toWorkflowFailure(err);
    }
  }
}

const LIST_TOOLS_OPERATION = 'list_tools';

const TIMEOUT_KEYS = ['scheduleToCloseTimeout', 'scheduleToStartTimeout', 'startToCloseTimeout'] as const;

/**
 * Check options and return a copy without zero timeouts.
 *
 * The copy includes the event group list, so a later change to the caller's objects has no
 * effect. Temporal treats a zero timeout as unset, so the copy leaves it out, and the one-minute
 * defaults apply as when the timeout is not set.
 *
 * @throws ApplicationFailure of type `MCPUnsupportedOption` if options is not an object or has a
 *   bad value.
 */
function prepareOptions(options: NexusOperationOptions | undefined): NexusOperationOptions {
  if (options === undefined) return {};
  if (typeof options !== 'object' || options === null || Array.isArray(options)) {
    throw unsupportedOption('nexusOperationOptions must be an object');
  }
  const copy: { -readonly [K in keyof NexusOperationOptions]: NexusOperationOptions[K] } = { ...options };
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
  return ApplicationFailure.create({ message, type: 'MCPUnsupportedOption', nonRetryable: true });
}
const CANCELLATION_TYPES: readonly unknown[] = Object.values(NexusOperationCancellationType);

/**
 * Return why options has a bad value, or undefined. NexusMCPClient checks only the keys. The SDK
 * checks the values when it schedules the operation, and the server rejects a negative timeout.
 * Both fail the Workflow task, and each retry fails the same way.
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
 * Turn the errors that NexusMCPClient throws for an invalid request into a non-retryable
 * ApplicationFailure, and return other errors unchanged. In Workflow code, a TypeError or an
 * McpError fails the Workflow task, and each retry fails the same way.
 */
function toWorkflowFailure(err: unknown): unknown {
  if (err instanceof TypeError) {
    return ApplicationFailure.create({
      message: err.message,
      type: 'MCPUnsupportedOption',
      nonRetryable: true,
      cause: err,
    });
  }
  // Matched by name, so the MCP SDK stays out of the plugin's own dependencies.
  if (err instanceof Error && err.name === 'McpError') {
    return ApplicationFailure.create({ message: err.message, type: 'MCPError', nonRetryable: true, cause: err });
  }
  return err;
}
