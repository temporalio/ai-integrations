/**
 * Worker-side Activity implementations for the Google ADK Temporal plugin — no
 * module in the `./workflow` import graph reaches this one, so the
 * worker-runtime packages it pulls in (`@temporalio/activity`,
 * `@temporalio/workflow-streams/client`) stay out of the Workflow bundle.
 * Workflows pass a model/toolset name rather than a live `BaseLlm`/MCP session;
 * both are rebuilt here, and the plugin never puts API keys in activity inputs.
 *
 * This module runs on the worker, where `@google/adk` resolves to its full
 * (node) barrel — the one that includes MCP. The Workflow bundle pins ADK's web
 * surface, which does not.
 */

import type { BaseLlm, BaseLlmType, BaseToolset, Context as AdkToolContext, LlmRequest, LlmResponse } from '@google/adk';
import type { FunctionDeclaration } from '@google/genai';
import {
  ApigeeLlm,
  ChromeBuiltInLlm,
  Gemini,
  LLMRegistry,
  MCPSessionManager,
  MCPToolset,
  isBaseToolset,
  loadAlternateAdk,
  version as adkVersion,
} from '#google-adk-runtime';
import type { Duration } from '@temporalio/common';
import { ApplicationFailure, CancelledFailure } from '@temporalio/common';
import { Context as ActivityContext } from '@temporalio/activity';
import { FlushTimeoutError, WorkflowStreamClient } from '@temporalio/workflow-streams/client';

import type { AdkModelRuntime } from './adk-runtime-types.js';
import { requireFromPlugin } from './node-require.cjs';
import {
  MCP_ERROR_FAILURE_TYPE,
  MCP_RESOURCES_UNSUPPORTED_FAILURE_TYPE,
  MCP_TOOL_NOT_FOUND_FAILURE_TYPE,
  MCP_TOOLSET_FACTORY_TYPE_FAILURE_TYPE,
  MODEL_ERROR_FAILURE_TYPE,
  STREAM_ERROR_FAILURE_TYPE,
} from './error-types.js';
import { withSources } from './activity-sources.js';
import type { InvokeModelArgs, InvokeModelStreamingArgs, ModelActivities, WireLlmRequest } from './model.js';
import type { MCPCallToolArgs, MCPReadResourceArgs, MCPResourceContents, MCPToolsetFactory } from './mcp.js';

// Use the Worker's own structural check so both recognize the same cancellation.
const { isAbortError } = requireFromPlugin('@temporalio/common/lib/type-helpers') as typeof import(
  '@temporalio/common/lib/type-helpers'
);

const DEFAULT_STREAM_BATCH_INTERVAL = '100 milliseconds';

const RETRYABLE_STATUS = new Set([408, 409, 429]);

/**
 * Lets a cancellation out of an Activity untouched, ahead of any failure
 * classification.
 *
 * The Worker reports an Activity as cancelled only when a cancel was requested
 * *and* the error leaving the Activity function is a `CancelledFailure` or an
 * `AbortError` (`Activity.run` in `@temporalio/worker`); everything else is a
 * failure and is retried under the Activity's retry policy. Every catch in this
 * module funnels through {@link toApplicationFailure}, so without this guard a
 * client that rejects once its `AbortSignal` fires would turn a cancel into a
 * retryable `GoogleAdkModelError` / `GoogleAdkMCPError` and keep the attempt
 * chain going.
 *
 * Once the Activity's cancellation signal has fired, whatever rejection follows
 * is the client reacting to it, in whichever shape it chose: an `AbortError`
 * from a `fetch`-based model client, or the `McpError` the MCP client wraps the
 * signal's reason in (`Protocol.request` in `@modelcontextprotocol/sdk` rejects
 * with `new McpError(ErrorCode.RequestTimeout, String(reason))`, so neither
 * `instanceof CancelledFailure` nor an `AbortError` name survives). What the
 * Worker must see is the cancellation itself, so the signal's reason is raised:
 * the `CancelledFailure` the Worker aborted with, which also lets a pause or a
 * reset be reported as such rather than as a plain cancel.
 *
 * Call it first in every Activity catch, before classifying.
 */
function rethrowIfCancelled(err: unknown, signal: AbortSignal): void {
  if (!signal.aborted) return;
  // Already the shape the Worker wants; keep the original reason and stack.
  if (err instanceof CancelledFailure) throw err;
  if (signal.reason instanceof CancelledFailure) throw signal.reason;
  // A signal aborted without a `CancelledFailure` reason (a test harness, or an
  // older Worker): an `AbortError` reports as cancelled on its own, anything
  // else is wrapped so the cancel still wins over the client's framing.
  if (isAbortError(err)) throw err;
  throw new CancelledFailure('Activity cancelled', [], err instanceof Error ? err : undefined);
}

/** Kept local (not imported from `plugin.ts`) to avoid an import cycle. @internal */
export interface ModelActivitiesOptions {
  /** Reconstructs a `BaseLlm` from a model name; defaults to the ADK registry. */
  modelProvider?: (model: string) => BaseLlm;
}

const workerModelRuntime = { LLMRegistry, Gemini, ApigeeLlm, ChromeBuiltInLlm };

function findRegistryModel(
  runtime: AdkModelRuntime,
  model: string
): { Model: BaseLlmType; builtIn: boolean } | undefined {
  let Model: BaseLlmType;
  try {
    Model = runtime.LLMRegistry.resolve(model);
  } catch (err) {
    // ADK 2.0–2.3 report a missing model with a plain Error from resolve().
    if (!(err instanceof Error) || err.message !== `Model ${model} not found.`) throw err;
    return undefined;
  }
  return { Model, builtIn: Model === runtime.Gemini || Model === runtime.ApigeeLlm || Model === runtime.ChromeBuiltInLlm };
}

async function resolveRegistryModel(model: string): Promise<BaseLlm> {
  const workerMatch = findRegistryModel(workerModelRuntime, model);
  if (workerMatch && !workerMatch.builtIn) return new workerMatch.Model({ model });

  const alternate = await loadAlternateAdk();
  if (!workerMatch) return alternate.LLMRegistry.newLlm(model);

  const alternateMatch = findRegistryModel(alternate, model);
  const Model = alternateMatch && !alternateMatch.builtIn ? alternateMatch.Model : workerMatch.Model;
  return new Model({ model });
}

/** @internal */
export function createModelActivities(options: ModelActivitiesOptions = {}): ModelActivities {
  // Read once, so the Activities use the provider recorded with them below.
  // It is still called as a method of `options`, as before, so a provider
  // that reads `this` keeps working.
  const { modelProvider } = options;
  const resolveModel = (model: string): BaseLlm | Promise<BaseLlm> =>
    modelProvider?.call(options, model) ?? resolveRegistryModel(model);

  const activities: ModelActivities = {
    async 'adk-invokeModel'(args: InvokeModelArgs): Promise<LlmResponse[]> {
      const abortSignal = ActivityContext.current().cancellationSignal;
      const stopHeartbeat = startAdaptiveHeartbeat();
      try {
        const model = await resolveModel(args.model);
        const request = fromWireRequest(args.request);
        const responses: LlmResponse[] = [];
        for await (const response of model.generateContentAsync(request, false, abortSignal)) {
          responses.push(response);
        }
        return responses;
      } catch (err) {
        rethrowIfCancelled(err, abortSignal);
        throw toApplicationFailure(err);
      } finally {
        stopHeartbeat();
      }
    },

    async 'adk-invokeModelStreaming'(args: InvokeModelStreamingArgs): Promise<LlmResponse[]> {
      const abortSignal = ActivityContext.current().cancellationSignal;
      const stopHeartbeat = startAdaptiveHeartbeat();
      let stream: ReturnType<typeof WorkflowStreamClient.fromWithinActivity> | undefined;
      let publishFailure: ApplicationFailure | undefined;
      const responses: LlmResponse[] = [];
      try {
        stream = WorkflowStreamClient.fromWithinActivity({
          batchInterval: args.batchInterval ?? DEFAULT_STREAM_BATCH_INTERVAL,
        });
        const events = stream.topic<LlmResponse>(args.streamingTopic);
        const model = await resolveModel(args.model);
        const request = fromWireRequest(args.request);
        for await (const response of model.generateContentAsync(request, true, abortSignal)) {
          events.publish(response);
          responses.push(response);
        }
      } catch (err) {
        rethrowIfCancelled(err, abortSignal);
        throw toApplicationFailure(err);
      } finally {
        try {
          // Sends what is left; throws when a batch of the stream was not published.
          await stream?.[Symbol.asyncDispose]();
        } catch (err) {
          // Thrown below, only when the model call succeeded: it must not mask the model's error.
          publishFailure = streamPublishFailure(err, args);
        } finally {
          stopHeartbeat();
        }
      }
      if (publishFailure) {
        rethrowIfCancelled(publishFailure.cause, abortSignal);
        throw publishFailure;
      }
      return responses;
    },
  };
  // The provider may read `this`, so its receiver is part of what they depend on.
  return withSources(activities, modelProvider === undefined ? [] : [modelProvider, options]);
}

/**
 * Builds the per-server `<name>-listTools` / `<name>-callTool` /
 * `<name>-listResources` / `<name>-readResource` Activities. @internal
 */
export function createMCPActivities(
  toolsets: Record<string, MCPToolsetFactory> = {}
): Record<string, (args: never) => Promise<unknown>> {
  const activities: Record<string, (args: never) => Promise<unknown>> = {};
  for (const [name, factory] of Object.entries(toolsets)) {
    // Fail when the Worker is built, not in every MCP Activity.
    if (typeof factory !== 'function') {
      throw new TypeError(`MCP toolset factory '${name}' is ${describeValue(factory)}, not a function.`);
    }
    Object.assign(activities, withSources(mcpActivitiesForName(name, factory), [factory]));
  }
  return activities;
}

/** One live MCP session, as produced by ADK's `MCPSessionManager`. */
type MCPSession = Awaited<ReturnType<MCPSessionManager['createSession']>>;

/**
 * The resource methods ADK 2.0 added to `MCPToolset`, duck-typed so a
 * factory-supplied toolset (a real `MCPToolset`, or a test double) qualifies
 * without a class check across two ADK copies.
 */
interface ResourceCapableToolset {
  listResources(): Promise<string[]>;
  readResource(name: string): Promise<MCPResourceContents[]>;
}

function resourceCapable(toolset: BaseToolset, name: string): ResourceCapableToolset {
  const candidate = toolset as Partial<ResourceCapableToolset>;
  if (typeof candidate.listResources === 'function' && typeof candidate.readResource === 'function') {
    return candidate as ResourceCapableToolset;
  }
  throw ApplicationFailure.nonRetryable(
    `The toolset registered for MCP server '${name}' cannot serve resources: it has no ` +
      "'listResources' / 'readResource' methods. Return an MCPToolset (or MCPConnectionParams) from the factory.",
    MCP_RESOURCES_UNSUPPORTED_FAILURE_TYPE
  );
}

const [adkMajor = 0, adkMinor = 0] = adkVersion.split('.').map(Number);

// The `MCPConnectionParams` tags the installed ADK connects. ADK 2.3 adds
// `SseConnectionParams`; earlier releases return an unconnected session for it.
// The peer range stops at ADK 2.4, so a new tag comes with a change to that range.
const MCP_CONNECTION_PARAMS_TYPES: ReadonlySet<unknown> = new Set([
  'StdioConnectionParams',
  'StreamableHTTPConnectionParams',
  ...(adkMajor > 2 || (adkMajor === 2 && adkMinor >= 3) ? ['SseConnectionParams'] : []),
]);

// Names a value for an error message: `undefined`, `null`, `number`, or an object's class, such as `Promise`,
// with its `type` tag when it has one.
function describeValue(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value !== 'object' && typeof value !== 'function') return typeof value;
  const kind = (value as { constructor?: { name?: string } }).constructor?.name || typeof value;
  const tag = (value as { type?: unknown }).type;
  return typeof tag === 'string' ? `${kind} with type '${tag}'` : kind;
}

function createMcpToolset(name: string, factory: MCPToolsetFactory): ReturnType<MCPToolsetFactory> {
  const produced = factory();
  if (
    isBaseToolset(produced) ||
    (produced != null && typeof produced === 'object' && MCP_CONNECTION_PARAMS_TYPES.has(produced.type))
  ) {
    return produced;
  }
  // An async factory's rejection would otherwise go unhandled and stop the Worker process.
  if (produced instanceof Promise) produced.catch(() => undefined);
  // Only an ADK before 2.3 gets here with an SSE tag.
  if ((produced as { type?: unknown } | null | undefined)?.type === 'SseConnectionParams') {
    throw ApplicationFailure.nonRetryable(
      `MCP toolset factory '${name}' returned SseConnectionParams, which needs ADK 2.3 or later; ` +
        `this Worker has ADK ${adkVersion}.`,
      MCP_TOOLSET_FACTORY_TYPE_FAILURE_TYPE
    );
  }
  throw ApplicationFailure.nonRetryable(
    `MCP toolset factory '${name}' returned ${describeValue(produced)}, not a BaseToolset or MCPConnectionParams.`,
    MCP_TOOLSET_FACTORY_TYPE_FAILURE_TYPE
  );
}

function mcpActivitiesForName(
  name: string,
  factory: MCPToolsetFactory
): Record<string, (args: never) => Promise<unknown>> {
  return {
    [`${name}-listTools`]: async (): Promise<FunctionDeclaration[]> => {
      const abortSignal = ActivityContext.current().cancellationSignal;
      const stopHeartbeat = startAdaptiveHeartbeat();
      let owned: MCPToolset | undefined;
      try {
        const produced = createMcpToolset(name, factory);
        const toolset = isBaseToolset(produced) ? produced : (owned = new MCPToolset(produced));
        const tools = await toolset.getTools();
        // `_getDeclaration` is underscore-prefixed by ADK convention but is a
        // typed, documented `BaseTool` member; ADK's own default
        // `processLlmRequest` calls it the same way.
        return tools.map((tool) => tool._getDeclaration()).filter((d): d is FunctionDeclaration => d !== undefined);
      } catch (err) {
        rethrowIfCancelled(err, abortSignal);
        throw toApplicationFailure(err, MCP_ERROR_FAILURE_TYPE);
      } finally {
        try {
          await owned?.close();
        } catch {
          /* a close failure must not mask the primary result/error */
        }
        stopHeartbeat();
      }
    },

    [`${name}-callTool`]: async (args: MCPCallToolArgs): Promise<unknown> => {
      const abortSignal = ActivityContext.current().cancellationSignal;
      const stopHeartbeat = startAdaptiveHeartbeat();
      try {
        const produced = createMcpToolset(name, factory);
        if (!isBaseToolset(produced)) {
          return await withOneSession(new MCPSessionManager(produced), (session) =>
            session.callTool({ name: args.toolName, arguments: args.args }, undefined, { signal: abortSignal })
          );
        }
        const tools = await produced.getTools();
        const tool = tools.find((t) => t.name === args.toolName);
        if (!tool) {
          throw ApplicationFailure.nonRetryable(
            `Tool '${args.toolName}' not found on MCP server '${name}'.`,
            MCP_TOOL_NOT_FOUND_FAILURE_TYPE
          );
        }
        // The MCP tool reads `toolContext.abortSignal`; supply the Activity's
        // cancellation signal so a cancelled Workflow aborts the call.
        const toolContext = { abortSignal } as unknown as AdkToolContext;
        return await tool.runAsync({ args: args.args, toolContext });
      } catch (err) {
        rethrowIfCancelled(err, abortSignal);
        throw toApplicationFailure(err, MCP_ERROR_FAILURE_TYPE);
      } finally {
        stopHeartbeat();
      }
    },

    [`${name}-listResources`]: async (): Promise<string[]> => {
      const abortSignal = ActivityContext.current().cancellationSignal;
      const stopHeartbeat = startAdaptiveHeartbeat();
      try {
        const produced = createMcpToolset(name, factory);
        if (!isBaseToolset(produced)) {
          return await withOneSession(new MCPSessionManager(produced), (session) =>
            listResourceNames(session, abortSignal)
          );
        }
        const sessions = await adkSessionManager(produced);
        if (sessions) {
          return await withOneSession(sessions, (session) => listResourceNames(session, abortSignal));
        }
        const toolset = resourceCapable(produced, name);
        return await untilCancelled(() => toolset.listResources(), abortSignal);
      } catch (err) {
        rethrowIfCancelled(err, abortSignal);
        throw toApplicationFailure(err, MCP_ERROR_FAILURE_TYPE);
      } finally {
        stopHeartbeat();
      }
    },

    [`${name}-readResource`]: async (args: MCPReadResourceArgs): Promise<MCPResourceContents[]> => {
      const abortSignal = ActivityContext.current().cancellationSignal;
      const stopHeartbeat = startAdaptiveHeartbeat();
      try {
        const produced = createMcpToolset(name, factory);
        if (!isBaseToolset(produced)) {
          return await withOneSession(new MCPSessionManager(produced), (session) =>
            readResourceByName(session, args.name, abortSignal)
          );
        }
        const sessions = await adkSessionManager(produced);
        if (sessions) {
          return await withOneSession(sessions, (session) => readResourceByName(session, args.name, abortSignal));
        }
        const toolset = resourceCapable(produced, name);
        return await untilCancelled(() => toolset.readResource(args.name), abortSignal);
      } catch (err) {
        rethrowIfCancelled(err, abortSignal);
        throw toApplicationFailure(err, MCP_ERROR_FAILURE_TYPE);
      } finally {
        stopHeartbeat();
      }
    },
  };
}

/**
 * The session manager an unmodified ADK `MCPToolset` keeps, so the resource
 * Activities can issue its requests themselves, with the Activity's signal.
 *
 * ADK's `MCPToolset.listResources()` / `readResource(name)` take no
 * `AbortSignal` and read none from the Activity context
 * (`tools/mcp/mcp_toolset.ts`), so a cancelled Activity could neither interrupt
 * them nor tell the server: it would wait out the MCP request timeout. The same
 * `resources/list` / `resources/read` requests made through the toolset's own
 * manager behave like the connection-params path instead, aborting on cancel
 * and sending `notifications/cancelled`.
 *
 * The manager is a TypeScript-private field, so it is read duck-typed and a
 * future ADK that renames it falls back to {@link untilCancelled}. So does a
 * subclass that overrides a resource method, which keeps its override.
 */
async function adkSessionManager(toolset: BaseToolset): Promise<MCPSessionManager | undefined> {
  const Toolset = toolset instanceof MCPToolset ? MCPToolset : (await loadAlternateAdk()).MCPToolset;
  if (!(toolset instanceof Toolset)) return undefined;
  if (
    toolset.listResources !== Toolset.prototype.listResources ||
    toolset.getResourceInfo !== Toolset.prototype.getResourceInfo ||
    toolset.readResource !== Toolset.prototype.readResource
  ) {
    return undefined;
  }
  const sessions = (toolset as unknown as { mcpSessionManager?: Partial<MCPSessionManager> }).mcpSessionManager;
  return typeof sessions?.createSession === 'function' && typeof sessions.closeSession === 'function'
    ? (sessions as MCPSessionManager)
    : undefined;
}

/** `resources/list` over `session`, aborted (and the server told) when `signal` fires. */
async function listResourceNames(session: MCPSession, signal: AbortSignal): Promise<string[]> {
  const result = await session.listResources(undefined, { signal });
  return result.resources.map((resource) => resource.name);
}

/**
 * Resolves `name` to a URI and reads it, both over `session` and both aborted
 * (the server told) when `signal` fires. ADK's own `MCPToolset.readResource`
 * makes the same two requests over two sessions, with the same error messages.
 */
async function readResourceByName(
  session: MCPSession,
  name: string,
  signal: AbortSignal
): Promise<MCPResourceContents[]> {
  const listed = await session.listResources(undefined, { signal });
  const resource = listed.resources.find((candidate) => candidate.name === name);
  if (!resource) throw new Error(`Resource with name '${name}' not found.`);
  if (!resource.uri) throw new Error(`Resource '${name}' has no URI.`);
  const result = await session.readResource({ uri: resource.uri }, { signal });
  return result.contents as MCPResourceContents[];
}

/**
 * Runs `start()` but stops waiting once `signal` fires, rejecting with its
 * reason. For a resource toolset that is not an unmodified ADK `MCPToolset`,
 * whose methods offer no way to pass the signal: the Activity still ends
 * cancelled at once, but the request itself is not interrupted and runs on until
 * the toolset's own timeout.
 */
async function untilCancelled<T>(start: () => Promise<T>, signal: AbortSignal): Promise<T> {
  signal.throwIfAborted();
  let onAbort = (): void => undefined;
  const cancelled = new Promise<never>((_resolve, reject) => {
    onAbort = () => reject(signal.reason);
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([start(), cancelled]);
  } finally {
    signal.removeEventListener('abort', onAbort);
  }
}

/** Opens one MCP session from `sessions` for `fn` and closes it afterwards. */
async function withOneSession<T>(sessions: MCPSessionManager, fn: (session: MCPSession) => Promise<T>): Promise<T> {
  const session = await sessions.createSession();
  try {
    return await fn(session);
  } finally {
    try {
      await sessions.closeSession(session);
    } catch {
      /* a close failure must not mask the primary result/error */
    }
  }
}

/**
 * Rebuilds an {@link LlmRequest} from its wire shape (stripped live-object fields
 * restored as empty containers; tools re-derived from `config.tools`) and disables
 * the model's own HTTP retries so Temporal is the sole retry authority.
 */
function fromWireRequest(wire: WireLlmRequest): LlmRequest {
  const request = { ...wire, toolsDict: {}, liveConnectConfig: {} } as LlmRequest;
  disableSdkRetries(request);
  return request;
}

/**
 * Pins the genai client to a single attempt (`config.httpOptions.retryOptions.attempts = 1`)
 * so Temporal's `RetryPolicy` is the sole retry authority — otherwise the SDK's own
 * retries nest a second loop inside each Activity attempt (a retry storm).
 */
function disableSdkRetries(request: LlmRequest): void {
  const config = (request.config ?? {}) as {
    httpOptions?: { retryOptions?: { attempts?: number } };
  };
  config.httpOptions = {
    ...config.httpOptions,
    retryOptions: { ...config.httpOptions?.retryOptions, attempts: 1 },
  };
  (request as { config: unknown }).config = config;
}

/**
 * Starts an auto-heartbeat at ~half the Activity's `heartbeatTimeout` so a slow
 * (thinking-mode) model call is not mistaken for a stuck worker. Returns a stop
 * function; a no-op when no heartbeat timeout is configured.
 *
 * These are the plugin's only heartbeats. The first goes out half the timeout
 * into the call, so a shorter call sends none and costs no Temporal Cloud Action.
 */
function startAdaptiveHeartbeat(): () => void {
  const heartbeatTimeoutMs = ActivityContext.current().info.heartbeatTimeoutMs;
  if (heartbeatTimeoutMs === undefined || heartbeatTimeoutMs <= 0) {
    return () => undefined;
  }
  const timer = setInterval(() => {
    try {
      ActivityContext.current().heartbeat();
    } catch {
      /* outside an Activity context (e.g. after return) — ignore */
    }
  }, heartbeatTimeoutMs / 2);
  if (typeof timer.unref === 'function') {
    timer.unref();
  }
  return () => clearInterval(timer);
}

/** @internal */
export function toApplicationFailure(err: unknown, baseType: string = MODEL_ERROR_FAILURE_TYPE): ApplicationFailure {
  if (err instanceof ApplicationFailure) {
    return err;
  }

  const status = readStatus(err);
  const headers = readHeaders(err);
  const message = err instanceof Error ? err.message : String(err);

  let retryable = status === undefined ? true : RETRYABLE_STATUS.has(status) || (status >= 500 && status < 600);
  const shouldRetry = headers?.['x-should-retry'];
  if (shouldRetry === 'false') {
    retryable = false;
  } else if (shouldRetry === 'true') {
    retryable = true;
  }

  return ApplicationFailure.create({
    message,
    type: status !== undefined ? `${baseType}.${status}` : baseType,
    nonRetryable: !retryable,
    nextRetryDelay: parseRetryAfter(headers),
  });
}

/** The gRPC status codes `INVALID_ARGUMENT` and `RESOURCE_EXHAUSTED`. */
const GRPC_INVALID_ARGUMENT = 3;
const GRPC_RESOURCE_EXHAUSTED = 8;

/**
 * The failure for a streamed model call that succeeded while a batch of its
 * stream was not published (`err` is what the stream client's dispose threw).
 * A retry calls the model again, so it is non-retryable when that retry would
 * fail the same way: the server refused the batch as invalid (gRPC
 * `INVALID_ARGUMENT`, as for a batch over its payload size limit or past the
 * run's Signal limit), the batch is over the server's gRPC message limit
 * (`RESOURCE_EXHAUSTED` "larger than max"; rate limiting uses the same code
 * with other messages), or the background flusher already retried the batch
 * for its `maxRetryDuration` and dropped it (`FlushTimeoutError`). Anything
 * else, such as a send during a server outage, stays retryable.
 */
function streamPublishFailure(err: unknown, args: InvokeModelStreamingArgs): ApplicationFailure {
  const chain = [...causeChain(err)];
  const refused = chain.some(
    (e) =>
      e.code === GRPC_INVALID_ARGUMENT ||
      (e.code === GRPC_RESOURCE_EXHAUSTED && /larger than max/.test(String(e.message)))
  );
  return ApplicationFailure.create({
    message:
      `Could not publish the stream of model '${args.model}' to topic '${args.streamingTopic}': ` +
      chain.map((e) => e.message).join(': '),
    type: STREAM_ERROR_FAILURE_TYPE,
    nonRetryable: err instanceof FlushTimeoutError || refused,
    cause: err instanceof Error ? err : undefined,
  });
}

/** Bound on how far down an error's `cause` chain the HTTP status/headers are looked for. */
const MAX_CAUSE_DEPTH = 8;

/**
 * Walks `err` and its `cause` chain — ADK 2.0 wraps MCP session failures as
 * `new Error('Failed to create MCP session: …', { cause })`, so the transport
 * error carrying the status sits one level down.
 */
function* causeChain(err: unknown): Generator<Record<string, unknown>> {
  let current: unknown = err;
  for (let depth = 0; depth < MAX_CAUSE_DEPTH && current && typeof current === 'object'; depth++) {
    yield current as Record<string, unknown>;
    current = (current as { cause?: unknown }).cause;
  }
}

function readStatus(err: unknown): number | undefined {
  for (const e of causeChain(err)) {
    if (typeof e.status === 'number') return e.status;
    if (typeof e.status === 'string' && /^\d+$/.test(e.status)) return Number(e.status);
    const response = e.response as Record<string, unknown> | undefined;
    if (response && typeof response === 'object') {
      if (typeof response.status === 'number') return response.status;
      if (typeof response.status === 'string' && /^\d+$/.test(response.status)) return Number(response.status);
    }
  }
  return undefined;
}

function readHeaders(err: unknown): Record<string, string> | undefined {
  for (const e of causeChain(err)) {
    const raw = e.headers ?? (e.response as Record<string, unknown> | undefined)?.headers;
    if (!raw || typeof raw !== 'object') continue;

    const maybeHeaders = raw as { forEach?: (cb: (value: string, key: string) => void) => void };
    if (typeof maybeHeaders.forEach === 'function') {
      const out: Record<string, string> = {};
      maybeHeaders.forEach((value, key) => {
        out[key.toLowerCase()] = value;
      });
      return out;
    }
    return Object.fromEntries(
      Object.entries(raw as Record<string, unknown>).map(([k, v]) => [k.toLowerCase(), String(v)])
    );
  }
  return undefined;
}

/**
 * Reads `retry-after-ms` / `retry-after` into a Temporal `Duration`.
 * `retry-after` accepts both RFC 7231 forms: delta-seconds and HTTP-date
 * (converted to a delta from now — fine here, this runs in an Activity).
 */
function parseRetryAfter(headers: Record<string, string> | undefined): Duration | undefined {
  if (!headers) return undefined;
  const ms = headers['retry-after-ms'];
  if (ms && /^\d+$/.test(ms)) return `${Number(ms)} milliseconds` as Duration;
  const retryAfter = headers['retry-after'];
  if (retryAfter) {
    if (/^\d+$/.test(retryAfter)) return `${Number(retryAfter)} seconds` as Duration;
    const dateMs = Date.parse(retryAfter);
    const now = Date.now();
    if (!Number.isNaN(dateMs) && dateMs > now) return `${dateMs - now} milliseconds` as Duration;
  }
  return undefined;
}
