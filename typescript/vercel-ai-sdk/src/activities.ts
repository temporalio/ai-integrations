import type {
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4FinishReason,
  LanguageModelV4GenerateResult,
  LanguageModelV4Usage,
  LanguageModelV4,
  EmbeddingModelV4Result,
  SharedV4FileData,
  SharedV4ProviderMetadata,
  SharedV4ProviderOptions,
  SharedV4Headers,
  SharedV4Warning,
  ProviderV4,
} from '@ai-sdk/provider';
import { AISDKError, APICallError, getErrorMessage } from '@ai-sdk/provider';
import { detectMediaType, isFullMediaType, isUrlSupported } from '@ai-sdk/provider-utils';
import { asSchema, createDownload, type Schema, type ToolExecutionOptions } from 'ai';
import type { MCPClient } from '@ai-sdk/mcp';
import { ApplicationFailure } from '@temporalio/common';
import { Context } from '@temporalio/activity';
import { WorkflowStreamClient } from '@temporalio/workflow-streams/client';
import { msOptionalToNumber, type Duration } from '@temporalio/common/lib/time';
import type { McpClientFactories, McpClientFactory } from './mcp';
import { withSources } from './activity-sources';
import { encodeContentFileData, encodeResultFileData } from './file-data';

const encoder = new TextEncoder();

// A slow provider call must not look like a lost Worker, and a cancellation request
// reaches the Activity only through heartbeats. This timer sends the only heartbeats, the
// first one half the timeout in, so a shorter call sends none.
function heartbeatUntilDisposed(): Disposable {
  const ctx = Context.current();
  const timeoutMs = ctx.info.heartbeatTimeoutMs;
  if (!timeoutMs) return { [Symbol.dispose]: () => {} };
  const timer = setInterval(() => ctx.heartbeat(), timeoutMs / 2);
  timer.unref();
  return { [Symbol.dispose]: () => clearInterval(timer) };
}

// The AI SDK marks provider errors that fail the same way on retry with `isRetryable: false`.
// Temporal owns the retries, so the Activity takes the same verdict.
function isFinalProviderError(error: unknown): error is APICallError {
  return APICallError.isInstance(error) && !error.isRetryable;
}

async function callProvider<T>(call: () => PromiseLike<T>): Promise<T> {
  try {
    return await call();
  } catch (error) {
    if (isFinalProviderError(error)) {
      throw ApplicationFailure.create({
        message: error.message,
        // The type the Worker gives a thrown error, so that failure handlers and
        // `nonRetryableErrorTypes` in use today continue to match.
        type: error.constructor.name,
        nonRetryable: true,
        cause: error,
      });
    }
    throw error;
  }
}

// JSON-RPC errors that a retry of the same request cannot fix: parse error, invalid request,
// method not found and invalid params. Internal errors, transport errors, timeouts, unknown codes
// and a lost session (see `isSessionLost`) stay retryable.
const MCP_INVALID_REQUEST = -32600;
const NON_RETRYABLE_MCP_ERROR_CODES = new Set([-32700, MCP_INVALID_REQUEST, -32601, -32602]);

// The messages that the Python MCP plugins also take as a lost session.
const MCP_SESSION_LOST_MESSAGES = new Set(['Session terminated', 'Session not found']);

interface JsonRpcError {
  code: number;
  message: string;
  data?: unknown;
  statusCode?: number;
}

// The JSON-RPC error response behind an MCP client error. `@ai-sdk/mcp` does not export
// `MCPClientError`, so it is recognised by name. After a retried tool call, the SDK puts the final
// error in the `cause` of an error that has no `code`.
function findJsonRpcError(error: unknown): JsonRpcError | undefined {
  while (AISDKError.isInstance(error) && error.name === 'MCPClientError') {
    const { code, message, data, statusCode, cause } = error as AISDKError & Partial<JsonRpcError>;
    if (code !== undefined) return { code, message, data, statusCode };
    error = cause;
  }
  return undefined;
}

// A server answers HTTP 404 for a session it no longer knows, for example after a restart, and can
// report it as an invalid request. The failed call drops the pooled connection, so a retry opens a
// new session. Older versions of `@ai-sdk/mcp` leave out the HTTP status of a JSON-RPC error, so
// the message is checked too.
function isSessionLost({ code, message, data, statusCode }: JsonRpcError): boolean {
  return (
    code === MCP_INVALID_REQUEST &&
    (statusCode === 404 || (data == null && MCP_SESSION_LOST_MESSAGES.has(message)))
  );
}

// An MCP request that fails the same way on retry becomes a non-retryable failure instead of an
// error that the Activity retry policy would retry until it gives up.
async function failNonRetryableMcpError<T>(request: () => Promise<T>): Promise<T> {
  try {
    return await request();
  } catch (error) {
    const rpcError = findJsonRpcError(error);
    if (rpcError !== undefined && NON_RETRYABLE_MCP_ERROR_CODES.has(rpcError.code) && !isSessionLost(rpcError)) {
      // No `cause`: the original error holds the whole error response of the server, and Event
      // History must not record its `data`.
      throw ApplicationFailure.create({
        message: rpcError.message,
        // The type the other MCP integrations give to the same failure.
        type: 'MCPProtocolError',
        nonRetryable: true,
        details: [rpcError.code],
      });
    }
    throw error;
  }
}

// Raw HTTP bodies repeat the prompt and the returned content, and a request body can hold
// downloaded file bytes. Event History must not record them.
function withoutBody<T extends object>(value: T | undefined): Omit<T, 'body'> | undefined {
  if (value === undefined) return undefined;
  const { body: _body, ...rest } = value as T & { body?: unknown };
  return rest;
}

/**
 * Arguments for invoking a language model activity.
 */
export interface InvokeModelArgs {
  modelId: string;
  options: LanguageModelV4CallOptions;
}

/**
 * Arguments for invoking a streaming language model activity.
 */
export interface InvokeModelStreamingArgs extends InvokeModelArgs {
  modelId: string;
  options: LanguageModelV4CallOptions;
  streamingTopic: string;
  streamingBatchInterval?: Duration;
}

/**
 * Result from a language model invocation.
 * This is an alias to the AI SDK's LanguageModelV4GenerateResult for type safety.
 */
export type InvokeModelResult = LanguageModelV4GenerateResult;

/**
 * Arguments for invoking an embedding model activity.
 * Note: AbortSignal is not included as it cannot be serialized across activity boundaries.
 * Temporal's workflow cancellation provides equivalent functionality.
 */
export interface InvokeEmbeddingModelArgs {
  modelId: string;
  values: string[];
  providerOptions?: SharedV4ProviderOptions;
  headers?: SharedV4Headers;
}

/**
 * Result from an embedding model invocation.
 * This is an alias to the AI SDK's EmbeddingModelV4Result for type safety.
 */
export type InvokeEmbeddingModelResult = EmbeddingModelV4Result;

export interface ListToolResult {
  description?: string;
  inputSchema: Schema<unknown>;
}

export interface ListToolArgs {
  clientArgs?: unknown;
}

export interface CallToolArgs {
  clientArgs?: unknown;
  name: string;
  input: unknown;
  options: ToolExecutionOptions<unknown>;
}

/**
 * Options controlling MCP connection reuse for {@link createActivities}.
 */
export interface CreateActivitiesOptions {
  /**
   * How long an idle MCP client connection is kept open (and reused across
   * `listTools`/`callTool` activity invocations) before it's closed. The timer
   * resets on every reuse. Accepts a millisecond number or a duration string
   * (e.g. `'5 minutes'`), like `startToCloseTimeout`. Defaults to
   * {@link MCP_CONNECTION_IDLE_MS} (5 minutes).
   *
   * Pass `0` to disable connection reuse and restore the original
   * create-then-close-per-call behavior, for MCP servers/transports that
   * don't tolerate a reused or concurrent session.
   */
  mcpConnectionIdleTimeout?: Duration;

  /**
   * Downloads a prompt file or image URL that the model does not support, before the
   * model activity calls the model. Defaults to `createDownload()` from `ai`.
   */
  download?: (options: {
    url: URL;
    abortSignal?: AbortSignal;
  }) => PromiseLike<{ data: Uint8Array; mediaType: string | undefined }>;
}

/**
 * Default for how long an idle MCP connection is kept open before it's closed.
 * Override via {@link CreateActivitiesOptions.mcpConnectionIdleTimeout}.
 */
export const MCP_CONNECTION_IDLE_MS = 5 * 60 * 1000;

// Worker-process cache of MCP client connections, keyed by `${server name}:${JSON.stringify(clientArgs)}`
// so distinct `clientArgs` for the same server (e.g. different auth) get distinct connections. Activities
// run in the worker's Node process, so this module state is shared across every activity invocation on
// the worker, matching how `@temporalio/strands-agents`'s plugin scopes its connection cache.
//
// `refCount` tracks calls currently in flight against this connection. The idle-eviction timer is only
// armed while `refCount` is 0, so a connection is never closed out from under a call still using it,
// however long that call takes. `broken` marks a connection as suspect after a failed call; it's only
// actually evicted once `refCount` drops back to 0, so an error in one concurrent call can't tear down
// the session for sibling calls still mid-`execute()` on the same connection.
interface McpConnectionEntry {
  client: Promise<MCPClient>;
  idleTimer?: NodeJS.Timeout;
  refCount: number;
  broken: boolean;
}

const mcpConnections = new Map<string, McpConnectionEntry>();

function mcpConnectionKey(name: string, clientArgs: unknown): string {
  return `${name}:${JSON.stringify(clientArgs) ?? 'undefined'}`;
}

function clearIdleTimer(entry: McpConnectionEntry): void {
  if (entry.idleTimer === undefined) return;
  clearTimeout(entry.idleTimer);
  entry.idleTimer = undefined;
}

function armIdleTimer(key: string, entry: McpConnectionEntry, idleMs: number): void {
  clearIdleTimer(entry);
  const timer = setTimeout(() => void evictMcpConnection(key), idleMs);
  // Don't let an idle MCP connection keep the worker process alive.
  timer.unref?.();
  entry.idleTimer = timer;
}

/** Closes and evicts a single cached MCP connection, if present. Best-effort. */
async function evictMcpConnection(key: string): Promise<void> {
  const entry = mcpConnections.get(key);
  if (entry === undefined) return;
  mcpConnections.delete(key);
  clearIdleTimer(entry);
  try {
    const client = await entry.client;
    await client.close();
  } catch {
    // Best-effort; the session may already be broken.
  }
}

/**
 * Closes and evicts every cached MCP connection registered under the given server name, regardless of
 * `clientArgs`. Intended to be called from a Worker/plugin teardown hook so no MCP connection outlives
 * the Worker process.
 */
export async function _evictMcpConnectionsForServer(name: string): Promise<void> {
  const prefix = `${name}:`;
  await Promise.all(
    Array.from(mcpConnections.keys())
      .filter((key) => key.startsWith(prefix))
      .map((key) => evictMcpConnection(key))
  );
}

// Names a value for an error message: `undefined`, `null`, `number`, or an object's class, such as `Client`.
function describeValue(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value !== 'object' && typeof value !== 'function') return typeof value;
  return (value as { constructor?: { name?: string } }).constructor?.name || typeof value;
}

async function resolveMcpClient(name: string, factory: McpClientFactory, clientArgs: unknown): Promise<MCPClient> {
  // A factory connects to the server, so it can fail with a JSON-RPC error on `initialize`.
  const client = await failNonRetryableMcpError(async () => await factory(clientArgs));
  if (client == null || typeof client.tools !== 'function' || typeof client.close !== 'function') {
    // A rejected client may still hold a connection; release it before failing. Best-effort, so a
    // cleanup error can't replace the validation failure.
    if (typeof client?.close === 'function') {
      try {
        await client.close();
      } catch {
        // Ignore; report the validation failure below.
      }
    }
    throw ApplicationFailure.nonRetryable(
      `MCP client factory '${name}' returned ${describeValue(client)}, not a client with tools() and close() methods.`,
      'MCPClientFactoryTypeError'
    );
  }
  return client;
}

/**
 * Acquires the pooled MCP connection for `${name}:${clientArgs}`, creating it if absent, and marks it
 * in-use for the duration of one call. Cancels any pending idle-eviction timer and increments the
 * connection's in-flight refcount so it can't be evicted while this call is running, however long it
 * takes. Callers must pair this with a matching {@link releaseMcpConnection} in a `finally` block.
 */
function acquireMcpConnection(
  name: string,
  clientArgs: unknown,
  factory: McpClientFactory
): { client: Promise<MCPClient>; key: string; entry: McpConnectionEntry } {
  const key = mcpConnectionKey(name, clientArgs);
  let entry = mcpConnections.get(key);
  if (entry === undefined) {
    const client = resolveMcpClient(name, factory, clientArgs);
    entry = { client, refCount: 0, broken: false };
    mcpConnections.set(key, entry);
    // If the connect/factory call fails, drop the rejected promise so the next call retries
    // instead of caching the failure forever.
    client.catch(() => {
      if (mcpConnections.get(key) === entry) mcpConnections.delete(key);
    });
  }
  clearIdleTimer(entry);
  entry.refCount++;
  return { client: entry.client, key, entry };
}

/**
 * Releases one in-flight use of a pooled MCP connection acquired via {@link acquireMcpConnection}.
 * Only once the refcount drops back to 0 (no other concurrent call is still using it) does this either
 * evict the connection (if `broken`, i.e. the call that just finished failed) or re-arm the idle timer.
 *
 * Guarded by entry identity, not just the key: if this exact entry was already evicted (e.g. by a
 * teardown) and a fresh connection has since been cached under the same key, we must not touch that
 * unrelated new entry's refcount or timer.
 */
function releaseMcpConnection(key: string, entry: McpConnectionEntry, idleMs: number, broken: boolean): void {
  if (mcpConnections.get(key) !== entry) return;
  if (broken) entry.broken = true;
  entry.refCount = Math.max(0, entry.refCount - 1);
  if (entry.refCount > 0) return;
  if (entry.broken) {
    void evictMcpConnection(key);
    return;
  }
  armIdleTimer(key, entry, idleMs);
}

/**
 * Creates Temporal activities for AI model invocation using the provided AI SDK provider.
 * These activities allow workflows to call AI models while maintaining Temporal's
 * execution guarantees and replay safety.
 *
 * @param provider The AI SDK provider to use for model invocations
 * @param mcpClientFactories A mapping of server names to functions to create mcp clients
 * @param options Options controlling MCP connection reuse (see {@link CreateActivitiesOptions})
 * @returns An object containing the activity functions
 */
export function createActivities(
  provider: ProviderV4,
  mcpClientFactories?: McpClientFactories,
  options?: CreateActivitiesOptions
): object {
  const download = options?.download ?? createDownload();
  let activities = {
    async invokeModel(args: InvokeModelArgs): Promise<InvokeModelResult> {
      using _heartbeat = heartbeatUntilDisposed();
      const model = provider.languageModel(args.modelId);
      await prepareFileUrls(args.options, model, download);
      const result = await callProvider(() =>
        model.doGenerate({ ...args.options, abortSignal: Context.current().cancellationSignal })
      );
      return encodeResultFileData({
        ...result,
        request: withoutBody(result.request),
        response: withoutBody(result.response),
      });
    },

    /**
     * Streaming-aware model activity.
     *
     * Calls `model.doStream()`, publishes each yielded AI SDK stream part
     * as JSON to the stream side channel, and returns the assembled
     * `LanguageModelV4GenerateResult`. Consumers receive native AI SDK
     * stream-part types (text-delta, reasoning-delta, tool-input-delta,
     * response-metadata, finish, ...) and must tolerate part types they
     * don't recognize; no normalization happens here.
     */
    async invokeModelStreaming(args: InvokeModelStreamingArgs): Promise<InvokeModelResult> {
      // Declared first so it is disposed last, after the stream flush.
      using _heartbeat = heartbeatUntilDisposed();
      await using stream = WorkflowStreamClient.fromWithinActivity({
        batchInterval: args.streamingBatchInterval ?? '100 milliseconds',
      });
      const events = stream.topic(args.streamingTopic);

      const model = provider.languageModel(args.modelId);
      await prepareFileUrls(args.options, model, download);
      const streamResult = await callProvider(() =>
        model.doStream({ ...args.options, abortSignal: Context.current().cancellationSignal })
      );

      const content: LanguageModelV4Content[] = [];
      let finishReason: LanguageModelV4FinishReason = { unified: 'other', raw: undefined };
      let usage: LanguageModelV4Usage = {
        inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
        outputTokens: { total: undefined, text: undefined, reasoning: undefined },
      };
      const warnings: SharedV4Warning[] = [];
      let responseMetadata: Record<string, unknown> | undefined;
      let providerMetadata: SharedV4ProviderMetadata | undefined;
      let sawFinish = false;
      let sawError = false;
      let streamError: unknown;

      const textBlocks = new Map<string, { text: string; providerMetadata: SharedV4ProviderMetadata | undefined }>();
      const reasoningBlocks = new Map<string, { text: string; providerMetadata: SharedV4ProviderMetadata | undefined }>();

      const reader = streamResult.stream.getReader();

      while (true) {
        const { done, value } = await callProvider(() => reader.read());
        if (done) break;
        const part = encodeContentFileData(value);

        // Publish the raw stream part as JSON so consumers can switch on
        // the native AI SDK type. Accumulation below is for the final
        // assembled result this activity returns.
        events.publish(encoder.encode(JSON.stringify(part)));

        switch (part.type) {
          case 'stream-start':
            warnings.push(...part.warnings);
            break;
          case 'text-start':
            textBlocks.set(part.id, { text: '', providerMetadata: part.providerMetadata });
            break;
          case 'text-delta': {
            const block = textBlocks.get(part.id) ?? { text: '', providerMetadata: undefined };
            block.text += part.delta;
            block.providerMetadata = part.providerMetadata ?? block.providerMetadata;
            textBlocks.set(part.id, block);
            break;
          }
          case 'text-end': {
            const block = textBlocks.get(part.id);
            content.push({
              type: 'text',
              text: block?.text ?? '',
              providerMetadata: part.providerMetadata ?? block?.providerMetadata,
              ...(part.citations !== undefined && { citations: part.citations }),
            });
            textBlocks.delete(part.id);
            break;
          }
          case 'reasoning-start':
            reasoningBlocks.set(part.id, { text: '', providerMetadata: part.providerMetadata });
            break;
          case 'reasoning-delta': {
            const block = reasoningBlocks.get(part.id) ?? { text: '', providerMetadata: undefined };
            block.text += part.delta;
            block.providerMetadata = part.providerMetadata ?? block.providerMetadata;
            reasoningBlocks.set(part.id, block);
            break;
          }
          case 'reasoning-end': {
            const block = reasoningBlocks.get(part.id);
            content.push({
              type: 'reasoning',
              text: block?.text ?? '',
              providerMetadata: part.providerMetadata ?? block?.providerMetadata,
            });
            reasoningBlocks.delete(part.id);
            break;
          }
          case 'response-metadata':
            responseMetadata = {
              id: part.id,
              timestamp: part.timestamp,
              modelId: part.modelId,
            };
            break;
          case 'finish':
            finishReason = part.finishReason;
            usage = part.usage;
            providerMetadata = part.providerMetadata;
            sawFinish = true;
            break;
          case 'raw':
            // Provider-specific raw chunks are published above but not part of the assembled result.
            break;
          case 'error':
            sawError = true;
            streamError = part.error;
            break;
          default:
            // tool-call, tool-result, file, source, reasoning-file, custom,
            // tool-approval-request — collect as content (stream-part and
            // content shapes are identical for these types)
            if (
              'type' in part &&
              (part.type === 'tool-call' ||
                part.type === 'tool-result' ||
                part.type === 'file' ||
                part.type === 'source' ||
                part.type === 'reasoning-file' ||
                part.type === 'custom' ||
                part.type === 'tool-approval-request')
            ) {
              content.push(part);
            }
            break;
        }
      }

      // An `error` part signals a provider failure even when the stream still delivers a
      // `finish` part afterwards — fail the activity rather than return a partial result as
      // success.
      if (sawError) {
        const ending = sawFinish ? '' : ' and ended without a finish part';
        // `part.error` is untyped. Only an `APICallError` says whether a retry can help, so any
        // other value is left to the activity retry policy, as in `invokeModel`.
        throw ApplicationFailure.create({
          message: `Model stream emitted an error part${ending}: ${getErrorMessage(streamError)}`,
          // Every stream failure keeps the type `Error`, so that failure handlers and
          // `nonRetryableErrorTypes` in use today continue to match. The `cause` has the detail.
          type: 'Error',
          nonRetryable: isFinalProviderError(streamError),
          cause: streamError instanceof Error ? streamError : undefined,
        });
      }

      return {
        content,
        finishReason,
        usage,
        warnings,
        providerMetadata,
        request: withoutBody(streamResult.request),
        response: withoutBody(
          responseMetadata
            ? { ...responseMetadata, ...streamResult.response }
            : streamResult.response
        ),
      };
    },

    async invokeEmbeddingModel(args: InvokeEmbeddingModelArgs): Promise<InvokeEmbeddingModelResult> {
      using _heartbeat = heartbeatUntilDisposed();
      const model = provider.embeddingModel(args.modelId);
      const result = await callProvider(() =>
        model.doEmbed({
          values: args.values,
          providerOptions: args.providerOptions,
          headers: args.headers,
          abortSignal: Context.current().cancellationSignal,
        })
      );
      return { ...result, response: withoutBody(result.response) };
    },
  };
  withSources(activities, [provider, options?.download]);
  if (mcpClientFactories !== undefined) {
    const idleMs = msOptionalToNumber(options?.mcpConnectionIdleTimeout) ?? MCP_CONNECTION_IDLE_MS;
    Object.entries(mcpClientFactories).forEach(([name, func]) => {
      // Fail when the Worker is built, not in every MCP Activity.
      if (typeof func !== 'function') {
        throw new TypeError(`MCP client factory '${name}' is ${describeValue(func)}, not a function.`);
      }
      activities = {
        ...activities,
        ...withSources(activitiesForName(name, func, idleMs), [func, idleMs]),
      };
    });
  }
  return activities;
}

type PromptFilePart = { data: SharedV4FileData; mediaType: string };

/**
 * Restores `URL` objects in prompt file data, then downloads each URL the model does not
 * support, in the prompt locations `generateText` downloads from. Returns true when it
 * downloaded a file.
 */
async function prepareFileUrls(
  options: LanguageModelV4CallOptions,
  model: LanguageModelV4,
  download: NonNullable<CreateActivitiesOptions['download']>
): Promise<boolean> {
  const downloadable: { part: PromptFilePart; url: URL }[] = [];
  const visit = (part: PromptFilePart, canDownload: boolean): void => {
    if (part.data.type !== 'url') return;
    // The JSON payload converter turns a `URL` into its `href` string.
    const url = (part.data.url = new URL(part.data.url));
    if (canDownload) downloadable.push({ part, url });
  };
  for (const message of options.prompt) {
    if (message.role === 'system') continue;
    for (const part of message.content) {
      if (part.type === 'file') visit(part, message.role === 'user');
      else if (part.type === 'reasoning-file') visit(part, false);
      else if (part.type === 'tool-result' && part.output.type === 'content') {
        for (const item of part.output.value) if (item.type === 'file') visit(item, true);
      }
    }
  }
  if (downloadable.length === 0) return false;
  const supportedUrls = await model.supportedUrls;
  const abortSignal = Context.current().cancellationSignal;
  const unsupported = downloadable.filter(
    ({ part, url }) =>
      !isUrlSupported({ mediaType: part.mediaType, url: url.toString(), supportedUrls })
  );
  await Promise.all(
    unsupported.map(async ({ part, url }) => {
      const file = await download({ url, abortSignal });
      part.data = { type: 'data', data: file.data };
      if (file.mediaType != null && !isFullMediaType(part.mediaType)) {
        part.mediaType = file.mediaType;
      }
      // `generateText` trusts an image signature in the bytes over the given media type.
      const imageType = detectMediaType({ data: file.data, topLevelType: 'image' });
      if (imageType != null) part.mediaType = imageType;
    })
  );
  return unsupported.length > 0;
}

async function extractTools(mcpClient: MCPClient): Promise<Record<string, ListToolResult>> {
  const tools = await mcpClient.tools();
  return Object.fromEntries(
    Object.entries(tools).map(([k, v]) => [
      k,
      {
        // Function-valued descriptions (resolved per tool context) cannot cross the
        // activity boundary; only plain strings are preserved.
        description: typeof v.description === 'string' ? v.description : undefined,
        // Convert the FlexibleSchema to a Schema so that the shape is known outside the activity
        inputSchema: asSchema(v.inputSchema),
      },
    ])
  );
}

async function callTool(mcpClient: MCPClient, args: CallToolArgs): Promise<unknown> {
  const tools = await mcpClient.tools();
  const tool = tools[args.name];
  if (tool === undefined) {
    throw ApplicationFailure.retryable(`Tool ${args.name} not found.`);
  }
  return await tool.execute(args.input, args.options);
}

function activitiesForName(name: string, mcpClientFactory: McpClientFactory, idleMs: number): object {
  async function listToolsActivity(args: ListToolArgs): Promise<Record<string, ListToolResult>> {
    if (idleMs <= 0) {
      // Opt-out: restore the original create-then-close-per-call behavior.
      const mcpClient = await resolveMcpClient(name, mcpClientFactory, args.clientArgs);
      try {
        return await failNonRetryableMcpError(() => extractTools(mcpClient));
      } finally {
        await mcpClient.close();
      }
    }
    const { client, key, entry } = acquireMcpConnection(name, args.clientArgs, mcpClientFactory);
    let broken = false;
    try {
      const mcpClient = await client;
      return await failNonRetryableMcpError(() => extractTools(mcpClient));
    } catch (err) {
      // The session may be broken (e.g. the server was restarted); mark it so it's dropped once no
      // concurrent call is still using it, instead of tearing down a connection siblings depend on.
      broken = true;
      throw err;
    } finally {
      releaseMcpConnection(key, entry, idleMs, broken);
    }
  }
  async function callToolActivity(args: CallToolArgs): Promise<unknown> {
    if (idleMs <= 0) {
      // Opt-out: restore the original create-then-close-per-call behavior.
      const mcpClient = await resolveMcpClient(name, mcpClientFactory, args.clientArgs);
      try {
        return await failNonRetryableMcpError(() => callTool(mcpClient, args));
      } finally {
        await mcpClient.close();
      }
    }
    const { client, key, entry } = acquireMcpConnection(name, args.clientArgs, mcpClientFactory);
    let broken = false;
    try {
      const mcpClient = await client;
      return await failNonRetryableMcpError(() => callTool(mcpClient, args));
    } catch (err) {
      // The session may be broken; mark it so it's dropped once no concurrent call is still using it,
      // instead of tearing down a connection siblings depend on.
      broken = true;
      throw err;
    } finally {
      releaseMcpConnection(key, entry, idleMs, broken);
    }
  }
  return {
    [name + '-listTools']: listToolsActivity,
    [name + '-callTool']: callToolActivity,
  };
}
