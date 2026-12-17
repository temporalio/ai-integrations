import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { MockActivityEnvironment } from '@temporalio/testing';
import { DefaultLogger, NativeConnection, Worker } from '@temporalio/worker';
import { Usage } from '@openai/agents-core';

export function createOptions() {
  return {
    modelProvider: {
      getModel: () => ({
        async getResponse() {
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

export async function verifyMixedFormat(load, loadOther, env, workerFormat) {
  const { OpenAIAgentsPlugin, SandboxClientProvider } = await load('@temporalio/openai-agents');
  const { OpenAIAgentsPlugin: ConnectionPlugin, OnHostSandboxClientProvider } =
    await loadOther('@temporalio/openai-agents');
  const { UserError } = await loadOther('@openai/agents-core');
  const { Manifest, SandboxError } = await loadOther('@openai/agents-core/sandbox');
  const options = createOptions();

  const errors = [
    [new UserError('invalid sandbox options'), 'UserError'],
    [new SandboxError('terminal', 'exec_transport_error', { retryable: false }), 'exec_transport_error'],
    [new SandboxError('transient', 'exec_transport_error', { retryable: true })],
    [Object.assign(new Error('unrelated'), { name: 'UserError' })],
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
