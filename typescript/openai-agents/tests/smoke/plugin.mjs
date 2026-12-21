import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { MockActivityEnvironment } from '@temporalio/testing';
import { DefaultLogger, NativeConnection, Worker } from '@temporalio/worker';
import { setTraceProcessors, Usage } from '@openai/agents-core';
import { trace } from '@opentelemetry/api';
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base';

// Load both Agents builds before clearing their default exporters for the smoke process.
createRequire(import.meta.url)('@openai/agents-core');
setTraceProcessors([]);

export function createOptions() {
  return {
    modelProvider: {
      getModel: () => ({
        async getResponse({ signal }) {
          assert.ok(signal instanceof AbortSignal);
          return {
            usage: new Usage({ requests: 1, inputTokens: 1, outputTokens: 1, totalTokens: 2 }),
            output: [{
              type: 'message',
              id: 'smoke',
              role: 'assistant',
              content: [{ type: 'output_text', text: 'smoke reply' }],
              status: 'completed',
            }],
          };
        },
      }),
    },
  };
}

export async function createPlugin(load, options = createOptions()) {
  const { OpenAIAgentsPlugin } = await load('@temporalio/openai-agents');
  return new OpenAIAgentsPlugin(options);
}

async function verifyModelErrors(load, loadOther) {
  const { OpenAIAgentsPlugin } = await load('@temporalio/openai-agents');
  const { AuthenticationError, RateLimitError } = await loadOther('openai');
  const env = new MockActivityEnvironment({}, { logger: new DefaultLogger('ERROR') });
  const cases = [
    [new AuthenticationError(401, undefined, 'invalid key', new Headers()), 'Authentication', undefined],
    [
      new RateLimitError(
        429,
        undefined,
        'quota exceeded',
        new Headers({ 'x-should-retry': 'false', 'retry-after': '2' })
      ),
      'RateLimit',
      2000,
    ],
  ];
  for (const [error, type, delay] of cases) {
    const plugin = new OpenAIAgentsPlugin({
      modelProvider: {
        getModel: () => ({
          async getResponse() {
            throw error;
          },
        }),
      },
    });
    const { activities } = plugin.configureWorker({ taskQueue: 'smoke-model-errors' });
    await assert.rejects(
      env.run(activities.invokeModelActivity, {
        modelName: 'smoke',
        request: { input: 'smoke', modelSettings: {}, tools: [], outputType: 'text', handoffs: [], tracing: false },
      }),
      { type: `ModelInvocationError.${type}`, nonRetryable: true, nextRetryDelay: delay, cause: error }
    );
  }
}

async function verifyActivityTracing(load, workerFormat) {
  const { dispatchTrace, generateSpanId, generateTraceId, getGlobalTraceProvider } = await load('@openai/agents-core');
  const { createTracerProvider } = await load('@temporalio/openai-agents/otel');
  const exporter = new InMemorySpanExporter();
  const provider = createTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] });
  trace.setGlobalTracerProvider(provider);
  try {
    const agents = getGlobalTraceProvider();
    agents.setDisabled(false);
    const name = `mixed-loader-${workerFormat}`;
    await dispatchTrace(agents.createTrace({ name }));
    const { OpenAIAgentsPlugin } = await load('@temporalio/openai-agents');
    const { sinks } = new OpenAIAgentsPlugin(createOptions()).configureWorker({ taskQueue: 'smoke-tracing' });
    const dispatch = sinks.__temporal_openai_agents_tracing.dispatch.fn;
    for (const forwardToOtel of [false, true]) {
      const trace = { type: 'trace', traceId: generateTraceId(), name: `workflow-${forwardToOtel}`, groupId: null };
      const span = {
        type: 'trace.span',
        spanId: generateSpanId(),
        traceId: trace.traceId,
        parentId: null,
        spanData: { type: 'custom', name: `child-${forwardToOtel}`, data: {} },
        startedAt: '2026-01-01T00:00:00Z',
        endedAt: '2026-01-01T00:00:01Z',
        error: null,
      };
      await dispatch({}, { kind: 'trace_start', trace, forwardToOtel });
      await dispatch({}, { kind: 'span_started', span, forwardToOtel });
      await dispatch({}, { kind: 'span_complete', span, forwardToOtel });
      await dispatch({}, { kind: 'trace_end', trace, forwardToOtel });
    }
    assert.deepEqual(exporter.getFinishedSpans().map((span) => span.name), [name, 'child-true', 'workflow-true']);
  } finally {
    trace.disable();
    await provider.shutdown();
  }
}

async function verifySandboxEnvironment(load, loadOther) {
  const { OpenAIAgentsPlugin, SandboxClientProvider } = await load('@temporalio/openai-agents');
  const { workerEnvValue } = await load('@temporalio/openai-agents/workflow');
  const workerSdk = await load('@openai/agents-core/sandbox');
  const backendSdk = await loadOther('@openai/agents-core/sandbox');
  const name = 'TEMPORAL_OPENAI_AGENTS_SMOKE_SANDBOX_ENV';
  const workerValue = 'worker-only-value';
  const backendValue = 'backend-only-value';

  class BackendReference extends backendSdk.EnvValueReference {
    static type = 'smoke.backend-reference';
    serialize() { return {}; }
    async resolve() { return backendValue; }
  }

  const input = {
    manifest: {
      version: 1,
      root: '/workspace',
      entries: {},
      environment: {
        TEST_VALUE: workerSdk.serializeEnvValueReference(workerEnvValue(name)),
        BACKEND_VALUE: { type: BackendReference.type },
        PLAIN: { value: 'plain' },
      },
      users: [],
      groups: [],
      extraPathGrants: [],
      remoteMountCommandAllowlist: [],
    },
  };
  const hydrate = async (manifest) => {
    const copied = backendSdk.cloneManifest(manifest);
    assert.ok(backendSdk.isEnvValueReference(copied.environment.TEST_VALUE));
    assert.ok(copied.environment.BACKEND_VALUE instanceof BackendReference);
    const environment = await copied.resolveEnvironment();
    assert.equal(environment.TEST_VALUE, workerValue);
    assert.equal(environment.BACKEND_VALUE, backendValue);
    return { manifest: copied, environment };
  };
  const session = (state) => ({
    state,
    async applyManifest(update) {
      assert.ok(update instanceof backendSdk.Manifest);
      this.state = await hydrate(update);
    },
  });
  const backend = {
    async create({ manifest }) {
      return session(await hydrate(manifest));
    },
    async resume(state) {
      assert.ok(state.manifest instanceof backendSdk.Manifest);
      assert.ok(state.manifest.environment.BACKEND_VALUE instanceof BackendReference);
      assert.deepEqual(state.environment, {
        TEST_VALUE: workerValue,
        BACKEND_VALUE: backendValue,
        PLAIN: 'updated',
      });
      assert.equal(state.__temporal_openai_agents_manifest_sdk_format, undefined);
      return session(state);
    },
  };

  const activity = new MockActivityEnvironment({}, { logger: new DefaultLogger('ERROR') });
  const sandboxActivities = (resolvableWorkerEnvVars) => {
    const plugin = new OpenAIAgentsPlugin({
      ...createOptions(),
      sandboxClientProviders: [new SandboxClientProvider('smoke', backend)],
      resolvableWorkerEnvVars,
    });
    return plugin.configureWorker({ taskQueue: 'smoke-sandbox-environment' }).activities;
  };

  const unregister = backendSdk.registerEnvValueReference(BackendReference, () => new BackendReference());
  const previous = process.env[name];
  process.env[name] = workerValue;
  try {
    const activities = sandboxActivities([name]);
    const { state } = await activity.run(activities['smoke-sandbox-client-create'], input);
    assert.deepEqual(state.manifest.environment, input.manifest.environment);
    assert.deepEqual(state.providerState.environment, { PLAIN: 'plain' });

    const update = {
      ...input.manifest,
      environment: { ...input.manifest.environment, PLAIN: { value: 'updated' } },
    };
    const updatedManifest = await activity.run(activities['smoke-sandbox-session-apply-manifest'], {
      state,
      manifest: update,
    });
    assert.deepEqual(updatedManifest.environment, update.environment);
    const serialized = await activity.run(activities['smoke-sandbox-client-serialize-session-state'], { state });
    assert.deepEqual(serialized.manifest.environment, update.environment);
    assert.deepEqual(serialized.providerState.environment, { PLAIN: 'updated' });

    // Use a fresh provider with no live sessions and no backend deserializer.
    const resume = sandboxActivities([name])['smoke-sandbox-client-resume'];
    const legacyState = { ...serialized, providerState: { environment: serialized.providerState.environment } };
    const legacy = await activity.run(resume, { state: legacyState, trustedManifest: update });
    assert.deepEqual(legacy.state.manifest.environment, update.environment);

    // If both builds register the type, resume must still use the backend's registration.
    class WorkerReference extends workerSdk.EnvValueReference {
      static type = BackendReference.type;
      serialize() { return {}; }
      async resolve() { throw new Error('The Worker registry cannot materialize this backend reference'); }
    }
    const unregisterWorker = workerSdk.registerEnvValueReference(WorkerReference, () => new WorkerReference());
    try {
      const resumed = await activity.run(resume, { state: serialized, trustedManifest: update });
      assert.deepEqual(resumed.state.manifest.environment, update.environment);
      assert.deepEqual(resumed.state.providerState.environment, { PLAIN: 'updated' });
    } finally {
      unregisterWorker();
    }

    const invalidManifest = {
      ...input.manifest,
      environment: { ...input.manifest.environment, BACKEND_VALUE: { type: 'smoke.unregistered' } },
    };
    await assert.rejects(
      activity.run(activities['smoke-sandbox-client-create'], { manifest: invalidManifest }),
      { type: 'SandboxSessionStateInvalid', nonRetryable: true, message: /Unknown environment value reference type/ }
    );
    await assert.rejects(
      activity.run(sandboxActivities([])['smoke-sandbox-client-create'], input),
      { type: 'WorkerEnvValueError', nonRetryable: true }
    );
  } finally {
    unregister();
    if (previous === undefined) delete process.env[name];
    else process.env[name] = previous;
  }
}

export async function verifyMixedFormat(load, loadOther, env, workerFormat) {
  await verifySandboxEnvironment(load, loadOther);
  await verifyModelErrors(load, loadOther);
  await verifyActivityTracing(load, workerFormat);

  const { OpenAIAgentsPlugin, SandboxClientProvider } = await load('@temporalio/openai-agents');
  const {
    OpenAIAgentsPlugin: ConnectionPlugin,
    OnHostSandboxClientProvider,
    StatefulMCPServerProvider,
    StatelessMCPServerProvider,
  } = await loadOther('@temporalio/openai-agents');
  const { UserError } = await loadOther('@openai/agents-core');
  const { Manifest, SandboxError } = await loadOther('@openai/agents-core/sandbox');
  const options = createOptions();

  const serverFactory = () => { throw new Error('Registration does not call the server factory'); };
  const mcp = new OpenAIAgentsPlugin({
    ...options,
    mcpServerProviders: [
      new StatefulMCPServerProvider('smoke', serverFactory, env.nativeConnection),
      new StatelessMCPServerProvider('smoke', serverFactory),
    ],
  });
  const activityName = 'smoke-stateful-server-session';
  const { activities } = mcp.configureWorker({ taskQueue: 'smoke-mcp' });
  assert.equal(typeof activities[activityName], 'function');
  assert.equal(typeof activities['smoke-stateless-list-tools'], 'function');
  assert.throws(() => mcp.configureWorker({
    taskQueue: 'smoke-mcp',
    activities: { [activityName]: async () => {} },
  }), /OpenAIAgentsPlugin provider 'smoke' would replace/);

  const errors = [
    [new UserError('invalid sandbox options'), 'UserError'],
    [new SandboxError('terminal', 'exec_transport_error', { retryable: false }), 'exec_transport_error'],
    [new SandboxError('transient', 'exec_transport_error', { retryable: true })],
    [Object.assign(new Error('unrelated'), { name: 'UserError' })],
    [new TypeError('unrelated backend error')],
  ];
  for (const [error, type] of errors) {
    const provider = new SandboxClientProvider('smoke', {
      async create() {
        throw error;
      },
    });
    const plugin = new OpenAIAgentsPlugin({ ...options, sandboxClientProviders: [provider] });
    const { activities } = plugin.configureWorker({ taskQueue: 'smoke-sandbox-errors' });
    const activity = new MockActivityEnvironment({}, { logger: new DefaultLogger('ERROR') });
    await assert.rejects(activity.run(activities['smoke-sandbox-client-create'], {}), (err) => {
      if (type === undefined) return err === error;
      assert.equal(err.type, type);
      assert.equal(err.nonRetryable, true);
      assert.equal(err.cause, error);
      return true;
    });
  }

  const provider = new OnHostSandboxClientProvider(
    'smoke',
    {
      async create() {
        return { state: { manifest: new Manifest() } };
      },
    },
    { workerName: 'mixed' }
  );
  const taskQueue = `openai-sandbox-smoke-${workerFormat}-${process.pid}`;
  const connection = await NativeConnection.connect({
    address: env.address,
    plugins: [new ConnectionPlugin(options)],
  });
  try {
    const worker = await Worker.create({
      connection,
      taskQueue,
      workflowsPath: fileURLToPath(new URL('./workflows.mjs', import.meta.url)),
      plugins: [new OpenAIAgentsPlugin({ ...options, sandboxClientProviders: [provider] })],
    });
    const sessionQueue = await worker.runUntil(() => env.client.workflow.execute('sandboxSmokeWorkflow', {
      taskQueue,
      workflowId: taskQueue,
      workflowExecutionTimeout: '30 seconds',
    }));
    assert.equal(sessionQueue, `${taskQueue}/smoke@mixed`);
  } finally {
    await connection.close();
  }
}
