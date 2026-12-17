import { BedrockModel, type McpClient, type Model } from '@strands-agents/sdk';
import type { Duration } from '@temporalio/common';
import { msOptionalToNumber } from '@temporalio/common/lib/time';
import type { Context as ActivityContext } from '@temporalio/activity';
import type { ActivityInboundCallsInterceptor, BundleOptions, Worker, WorkerOptions } from '@temporalio/worker';
import { SimplePlugin } from '@temporalio/plugin';
import { rewriteError } from './strands-errors';
import { ModelActivity } from './model-activity';
import type {
  GetModelConfigInput,
  InvokeModelInput,
  InvokeModelStreamingInput,
  InvokeStatefulModelInput,
  InvokeStatefulModelStreamingInput,
} from './model-activity';
import {
  GET_MODEL_CONFIG_ACTIVITY,
  INVOKE_STATEFUL_MODEL_ACTIVITY,
  INVOKE_STATEFUL_MODEL_STREAMING_ACTIVITY,
} from './temporal-model';
import {
  buildCallToolActivity,
  buildListToolsActivity,
  describeValue,
  MCP_CONNECTION_IDLE_MS,
  type McpClientFactory,
  type McpClientRegistration,
  McpConnections,
} from './temporal-mcp-client';

// What each Activity a StrandsPlugin builds was built from: its name, then what it depends on.
// configureWorker lets one of these replace another with the same entries: that is the same
// instance, or one built from the same options, registered twice (e.g. on the NativeConnection
// and the Worker).
const activitySources = new WeakMap<object, readonly unknown[]>();

function sameSources(a: object, b: object): boolean {
  const x = activitySources.get(a);
  const y = activitySources.get(b);
  return x !== undefined && y !== undefined && x.length === y.length && x.every((v, i) => v === y[i]);
}

const REMEDY =
  'Rename or remove the other Activity, run the other integration on its own Worker and task queue, ' +
  'or use one StrandsPlugin instance on this Worker.';

/**
 * Options for {@link StrandsPlugin}.
 *
 * - `models` — name → factory map. Each factory is called lazily on first
 *   use and the constructed model is cached for the worker's lifetime.
 *   `TemporalAgent({ model: 'name', ... })` selects which factory to invoke.
 *   If omitted, the plugin registers a single `BedrockModel` factory under
 *   the name `'bedrock'` to match Strands' own implicit default.
 *
 * - `mcpClients` — name → zero-argument MCP client factory map. The per-server
 *   `{name}-listTools` and `{name}-callTool` Activities reuse a connection for
 *   each server. `TemporalMCPClient({ server: 'name' })` selects that factory.
 *
 * - `mcpClientsWithFactoryArgument` — name → MCP client factory map for
 *   `TemporalMCPClient({ server: 'name', factoryArgument })`. The factory receives
 *   the argument as its only parameter, and the connection is scoped to that
 *   argument and Workflow Run ID.
 *
 *   Connections belong to this plugin instance and close when the last Worker
 *   using it stops. Tools are enumerated live on each `listTools`. By default
 *   (`TemporalMCPClient`'s `cacheTools: false`) the
 *   agent re-lists on each turn, so it picks up MCP-server changes (including
 *   redeploys) mid-workflow without restarting the worker; set `cacheTools:
 *   true` to list once at the start of the workflow instead.
 *
 * - `mcpConnectionIdleTimeout` — how long an idle MCP connection is
 *   kept open between MCP activities before it's disconnected. The window
 *   only starts once no activity is using the connection, so it never cuts off
 *   an in-flight call, however long it runs. Accepts a millisecond number or a
 *   duration string (e.g. `'5 minutes'`), like `startToCloseTimeout`. Defaults
 *   to {@link MCP_CONNECTION_IDLE_MS} (5 minutes).
 */
export interface StrandsPluginOptions {
  models?: Record<string, () => Model>;
  mcpClients?: Record<string, () => McpClient>;
  mcpClientsWithFactoryArgument?: Record<string, McpClientFactory>;
  mcpConnectionIdleTimeout?: Duration;
}

/** The plugin's model activities, whose context overflows the agent recovers from. */
const MODEL_ACTIVITIES = new Set(['invokeModel', 'invokeModelStreaming']);

/**
 * Rethrows Strands' interrupt and terminal errors from activities as typed, non-retryable
 * failures. The worker turns any other error an activity throws into a retryable
 * `ApplicationFailure` before a failure converter sees it, so this cannot be left to one.
 */
function strandsActivityInbound(ctx: ActivityContext): ActivityInboundCallsInterceptor {
  return {
    async execute(input, next) {
      try {
        return await next(input);
      } catch (err) {
        throw rewriteError(err, { benignOverflow: MODEL_ACTIVITIES.has(ctx.info.activityType) });
      }
    },
  };
}

/** Reads this package's version, which worker heartbeats report. Empty if it can't be read. */
function packageVersion(): string {
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    return (require('../package.json') as { version?: string }).version ?? '';
  } catch {
    return '';
  }
}

/**
 * Temporal plugin that runs Strands Agents inside Temporal workflows. Model,
 * MCP tool, and (via {@link workflow.activityAsTool}) custom-tool invocations
 * are routed through Temporal Activities for durable execution, retries, and
 * timeouts.
 *
 * Register on the worker:
 *
 * ```ts
 * const worker = new Worker({ ..., plugins: [new StrandsPlugin({...})] });
 * ```
 */
export class StrandsPlugin extends SimplePlugin {
  /** The package version, reported in worker heartbeats. */
  readonly version = packageVersion();

  constructor(options: StrandsPluginOptions = {}) {
    let modelFactories = options.models;
    let defaultName: string | undefined;
    if (modelFactories === undefined) {
      modelFactories = { bedrock: () => new BedrockModel({}) };
      defaultName = 'bedrock';
    } else {
      const names = Object.keys(modelFactories);
      if (names.length === 1) {
        defaultName = names[0];
      }
    }

    const modelActivity = new ModelActivity(modelFactories, defaultName);
    const activities: Record<string, (...args: never[]) => unknown> = {
      invokeModel: (input: InvokeModelInput) => modelActivity.invokeModel(input),
      invokeModelStreaming: (input: InvokeModelStreamingInput) => modelActivity.invokeModelStreaming(input),
      [INVOKE_STATEFUL_MODEL_ACTIVITY]: (input: InvokeStatefulModelInput) => modelActivity.invokeStatefulModel(input),
      [INVOKE_STATEFUL_MODEL_STREAMING_ACTIVITY]: (input: InvokeStatefulModelStreamingInput) =>
        modelActivity.invokeStatefulModelStreaming(input),
      [GET_MODEL_CONFIG_ACTIVITY]: (input: GetModelConfigInput) => modelActivity.getModelConfig(input),
    };
    // Without `models`, every plugin builds the same default.
    const modelSources = options.models === undefined ? [] : [options.models, defaultName];
    for (const [name, fn] of Object.entries(activities)) {
      activitySources.set(fn, [name, ...modelSources]);
    }

    const mcpClients = new Map(Object.entries(options.mcpClients ?? {}));
    const mcpClientsWithFactoryArgument = new Map(Object.entries(options.mcpClientsWithFactoryArgument ?? {}));
    const idleMs = msOptionalToNumber(options.mcpConnectionIdleTimeout);
    // This plugin's own MCP connections: the Workers that share this instance share
    // them, and another StrandsPlugin opens its own, even for the same server name.
    const connections = new McpConnections(idleMs);
    for (const [server, factory] of [...mcpClients, ...mcpClientsWithFactoryArgument]) {
      // Fail when the Worker is built, not in every MCP Activity.
      if (typeof factory !== 'function') {
        throw new TypeError(`MCP client factory '${server}' is ${describeValue(factory)}, not a function.`);
      }
    }

    for (const server of new Set([...mcpClients.keys(), ...mcpClientsWithFactoryArgument.keys()])) {
      // Register both Activity pairs so a mismatched handle gets a non-retryable configuration error.
      const registrations: McpClientRegistration[] = [
        { withFactoryArgument: false, factory: mcpClients.get(server) },
        { withFactoryArgument: true, factory: mcpClientsWithFactoryArgument.get(server) },
      ];
      for (const registration of registrations) {
        const listTools = buildListToolsActivity(server, registration, connections);
        const callTool = buildCallToolActivity(server, registration, connections);
        for (const fn of [listTools, callTool]) {
          activities[fn.name] = fn;
          activitySources.set(fn, [fn.name, registration.factory, idleMs ?? MCP_CONNECTION_IDLE_MS]);
        }
      }
    }

    // Closes the MCP connections once the last Worker using this plugin stops.
    const runContext = (next: () => Promise<void>): Promise<void> => connections.use(next);

    super({
      name: 'StrandsPlugin',
      activities,
      runContext,
      // A function, because the object form rebuilds the worker's interceptors without the
      // deprecated `activityInbound` key.
      workerInterceptors: (existing) => ({
        ...existing,
        activity: [...(existing?.activity ?? []), (ctx) => ({ inbound: strandsActivityInbound(ctx) })],
      }),
    });
  }

  /**
   * Adds the model and MCP Activities to the Worker.
   *
   * @throws TypeError if the Worker already has a different Activity with one of these names: a
   * caller Activity, another integration's Activity, or one from a `StrandsPlugin` that doesn't share
   * this one's `models` object, MCP client factories and idle timeout.
   */
  override configureWorker(options: WorkerOptions): WorkerOptions {
    const existing = options.activities as Record<string, unknown> | undefined;
    for (const [name, fn] of Object.entries(this.options.activities as object)) {
      const other = existing && Object.prototype.propertyIsEnumerable.call(existing, name) ? existing[name] : undefined;
      if (typeof other === 'function' && other !== fn && !sameSources(other, fn)) {
        throw new TypeError(
          `Duplicate registration of Activity '${name}': StrandsPlugin would replace a different Activity ` +
            `with this name. ${REMEDY}`
        );
      }
    }
    return super.configureWorker(options);
  }

  /**
   * Runs the Worker.
   *
   * @throws TypeError, before the Worker polls, if a plugin applied after this one replaced one of
   * its Activities with a different one. `Worker.create` applies the Worker's plugins in order, then
   * the `NativeConnection`'s.
   */
  override async runWorker(worker: Worker, next: (worker: Worker) => Promise<void>): Promise<void> {
    for (const [name, fn] of Object.entries(this.options.activities as object)) {
      const kept = worker.options.activities.get(name);
      if (kept === undefined || kept === fn || sameSources(kept, fn)) continue;
      // There is no public way to stop a Worker that has not run yet. Stopping it first means it
      // never polls; `next` then releases it as `run()` does, so `connection.close()` still works.
      (worker as unknown as { nativeWorker: { initiateShutdown(): void } }).nativeWorker.initiateShutdown();
      await next(worker).catch(() => undefined);
      throw new TypeError(
        `Duplicate registration of Activity '${name}': a plugin applied after StrandsPlugin replaced its ` +
          `Activity with this name. ${REMEDY}`
      );
    }
    return super.runWorker(worker, next);
  }

  /**
   * Extend the bundler config so workflow code can bundle `@strands-agents/sdk`:
   *
   * - Ignore worker-only / non-workflow-safe modules that the SDK index
   *   transitively pulls in but that are unreachable from workflow code.
   *   This covers:
   *   - `fs` (statically imported by `vended-plugins` and `vended-tools`).
   *   - Every `@strands-agents/sdk` model provider's HTTP SDK
   *     (`@aws-sdk/client-bedrock-runtime`, `@anthropic-ai/sdk`, `openai`,
   *     `@google/genai`, `ai`). The workers constructs models worker-side;
   *     workflow code only goes through {@link TemporalModel}.
   *   - `@aws-sdk/client-s3`, dynamically imported by the SDK's S3-backed
   *     `context-offloader` vended plugin. The offloader can run in workflows
   *     with in-memory storage; S3 I/O must run in Activities.
   *   - `@aws-sdk/client-s3vectors`, dynamically imported by the SDK's
   *     `S3VectorSearchStrategy`, which `S3Storage` imports.
   *   - `@temporalio/activity` and `@temporalio/client`, which the
   *     worker-only halves of {@link TemporalMCPClient}, {@link autoHeartbeat},
   *     and `@temporalio/workflow-streams/client` import.
   *   - `path` / `crypto`, pulled in transitively by the same worker-only code.
   *   - `node:crypto`, dynamically imported by `LocalFileStorage` through the
   *     unified storage entrypoint. In-memory storage does not use it.
   *
   * - Replace the dynamic-imported MCP transport helpers
   *   (`@modelcontextprotocol/sdk/client/{stdio,sse,streamableHttp}.js` and
   *   their `node:*` dependencies, plus `eventsource` and
   *   `eventsource-parser/stream`) with a stub module. MCP v2 bundles its
   *   transports into the client entrypoint, so their static EventSource
   *   imports must also be stubbed. Transport I/O only runs worker-side.
   *
   * - Inline async chunks so the bundle stays a single file — webpack's
   *   default JSONP chunk loader references `self`/`document`, neither of
   *   which exists in the workflow VM.
   */
  override configureBundler(options: BundleOptions): BundleOptions {
    const base = super.configureBundler(options);
    const prevHook = base.webpackConfigHook;
    const ignoreModules = [
      ...(base.ignoreModules ?? []),
      'fs',
      'path',
      'crypto',
      '@temporalio/activity',
      '@temporalio/client',
      '@aws-sdk/client-bedrock-runtime',
      '@aws-sdk/client-s3',
      '@aws-sdk/client-s3vectors',
      '@aws-sdk/middleware-websocket',
      '@anthropic-ai/sdk',
      'openai',
      '@google/genai',
      'ai',
    ];
    return {
      ...base,
      ignoreModules,
      webpackConfigHook: (config) => {
        (config.output ??= {}).asyncChunks = false;
        (config.optimization ??= {}).splitChunks = false;

        const plugins = [...(config.plugins ?? [])];
        plugins.push(emptyModuleRewritesPlugin() as (typeof plugins)[number]);
        const merged = { ...config, plugins };

        return prevHook ? prevHook(merged) : merged;
      },
    };
  }
}

/**
 * The slice of webpack's runtime API these rewrites use, read off the running
 * compiler (see {@link emptyModuleRewritesPlugin}).
 */
interface WebpackApi {
  NormalModuleReplacementPlugin: new (
    resourceRegExp: RegExp,
    newResource: (resource: { request: string }) => void
  ) => WebpackPlugin;
}

interface WebpackPlugin {
  apply(compiler: WebpackCompiler): void;
}

interface WebpackCompiler {
  /** webpack 5 exposes its own runtime API on the compiler. */
  webpack: WebpackApi;
}

/**
 * A webpack plugin that stubs out `@strands-agents/sdk`'s worker-only static and
 * dynamic imports — `node:*` builtins and the MCP client transports — with an
 * empty module, so they never reach the Workflow isolate. Paired with the
 * `ignoreModules` whitelist (see {@link StrandsPlugin.configureBundler}).
 *
 * webpack is taken from `compiler.webpack` rather than imported or borrowed off
 * another plugin's constructor: `@temporalio/strands-agents` doesn't depend on
 * webpack directly, and using the compiler's own webpack guarantees the exact
 * instance running the bundle regardless of how the SDK orders its own bundler
 * plugins — never a second copy.
 */
function emptyModuleRewritesPlugin(): WebpackPlugin {
  const empty = require.resolve('./empty-module');
  const ignorePattern =
    /^(?:node:(?:crypto|fs\/promises|os|path|process|stream)|@modelcontextprotocol\/sdk\/client\/(?:stdio|sse|streamableHttp)\.js|eventsource|eventsource-parser\/stream)$/;
  return {
    apply(compiler) {
      const { NormalModuleReplacementPlugin } = compiler.webpack;
      new NormalModuleReplacementPlugin(ignorePattern, (resource) => {
        resource.request = empty;
      }).apply(compiler);
    },
  };
}
