import assert from 'node:assert/strict';
import { MockActivityEnvironment } from '@temporalio/testing';

export function createOptions() {
  return { modelProvider: () => { throw new Error('Registration does not invoke the model'); } };
}

export async function createPlugin(load, options) {
  const { GoogleAdkPlugin } = await load('@temporalio/google-adk');
  if (options) return new GoogleAdkPlugin(options);
  const { LLMRegistry } = await load('@google/adk');
  const { FakeLlm } = await load('@temporalio/google-adk/testing');
  class SmokeModel extends FakeLlm {
    static supportedModels = ['smoke-model'];

    constructor({ model }) {
      super({ model, responses: [{ content: { role: 'model', parts: [{ text: 'smoke reply' }] } }] });
    }
  }
  LLMRegistry.register(SmokeModel);
  return new GoogleAdkPlugin();
}

export async function verifyMixedFormat(load, loadOther) {
  const { GoogleAdkPlugin } = await load('@temporalio/google-adk');
  const { GoogleAdkPlugin: ConnectionPlugin } = await loadOther('@temporalio/google-adk');
  const worker = new GoogleAdkPlugin().configureWorker({ taskQueue: 'smoke-adk' });
  const configured = new ConnectionPlugin().configureWorker(worker);
  assert.equal(configured.activities['adk-invokeModel'], worker.activities['adk-invokeModel']);

  const { MCPToolset } = await loadOther('@google/adk');

  const connection = { type: 'StreamableHTTPConnectionParams', url: 'http://localhost:1' };
  for (const operation of ['listResources', 'readResource']) {
    const toolset = new MCPToolset(connection);
    const env = new MockActivityEnvironment();
    const signals = [];
    const checkSignal = (request, signal) => {
      signals.push(signal);
      if (request === operation) {
        env.cancel();
        signal?.throwIfAborted();
      }
    };
    const session = {
      async listResources(_args, options) {
        checkSignal('listResources', options?.signal);
        return { resources: [{ name: 'smoke', uri: 'mcp://smoke' }] };
      },
      async readResource(_args, options) {
        checkSignal('readResource', options?.signal);
        return { contents: [] };
      },
    };
    // Keep ADK's actual resource methods and substitute the session transport.
    toolset.mcpSessionManager.createSession = async () => session;
    toolset.mcpSessionManager.closeSession = async () => {};
    const plugin = new GoogleAdkPlugin({ mcpToolsets: { smoke: () => toolset } });
    const { activities } = plugin.configureWorker({ taskQueue: 'smoke-adk' });
    await assert.rejects(env.run(activities[`smoke-${operation}`], { name: 'smoke' }));
    assert.deepEqual(signals, Array(operation === 'readResource' ? 2 : 1).fill(env.context.cancellationSignal));
  }

  const custom = new MCPToolset(connection);
  custom.listResources = async () => ['custom'];
  const plugin = new GoogleAdkPlugin({ mcpToolsets: { smoke: () => custom } });
  const { activities } = plugin.configureWorker({ taskQueue: 'smoke-adk' });
  assert.deepEqual(await new MockActivityEnvironment().run(activities['smoke-listResources']), ['custom']);
}
