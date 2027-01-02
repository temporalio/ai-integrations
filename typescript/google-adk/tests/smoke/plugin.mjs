import assert from 'node:assert/strict';
import { dirname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MockActivityEnvironment } from '@temporalio/testing';
import ts from 'typescript';

export function createOptions() {
  return { modelProvider: () => { throw new Error('Registration does not invoke the model'); } };
}

export async function createPlugin(load, options) {
  const { GoogleAdkPlugin } = await load('@temporalio/google-adk');
  if (options) return new GoogleAdkPlugin(options);
  await registerModel(load, ['smoke-model'], 'smoke reply');
  return new GoogleAdkPlugin();
}

async function registerModel(load, modelNames, reply) {
  const { LLMRegistry } = await load('@google/adk');
  const { FakeLlm } = await load('@temporalio/google-adk/testing');
  class SmokeModel extends FakeLlm {
    static supportedModels = modelNames;

    constructor({ model }) {
      super({ model, responses: [{ content: { role: 'model', parts: [{ text: reply }] } }] });
    }
  }
  LLMRegistry.register(SmokeModel);
}

function verifyLegacyDeclarations(require) {
  const fixture = fileURLToPath(new URL('./legacy-types.cts', import.meta.url));
  const lib = dirname(require.resolve('@temporalio/google-adk')) + sep;
  const program = ts.createProgram([fixture], {
    noEmit: true,
    strict: true,
    esModuleInterop: true,
    module: ts.ModuleKind.CommonJS,
    moduleResolution: ts.ModuleResolutionKind.Node10,
    target: ts.ScriptTarget.ES2022,
  });
  // Some upstream packages declare optional dependencies that the smoke consumer does not install.
  const files = program.getSourceFiles().filter(({ fileName }) => {
    const path = resolve(fileName);
    return path === fixture || path.startsWith(lib);
  });
  const diagnostics = files.flatMap((file) => program.getSemanticDiagnostics(file));
  assert.equal(diagnostics.length, 0, ts.formatDiagnostics(diagnostics, {
    getCanonicalFileName: (path) => path,
    getCurrentDirectory: () => process.cwd(),
    getNewLine: () => '\n',
  }));
}

export async function verifyMixedFormat(load, loadOther, _env, workerFormat) {
  if (workerFormat === 'esm') verifyLegacyDeclarations(loadOther);
  const { GoogleAdkPlugin } = await load('@temporalio/google-adk');
  const { GoogleAdkPlugin: ConnectionPlugin } = await loadOther('@temporalio/google-adk');
  const worker = new GoogleAdkPlugin().configureWorker({ taskQueue: 'smoke-adk' });
  const configured = new ConnectionPlugin().configureWorker(worker);
  const invokeModel = configured.activities['adk-invokeModel'];
  assert.equal(invokeModel, worker.activities['adk-invokeModel']);

  const alternateModel = `smoke-${workerFormat}-alternate`;
  const sharedName = `smoke-${workerFormat}-both-registries`;
  await registerModel(loadOther, [alternateModel, sharedName], 'other registry');
  await registerModel(load, [sharedName], 'worker registry');
  const replyFor = async (model) => {
    const [response] = await new MockActivityEnvironment().run(invokeModel, { model, request: { contents: [] } });
    return response?.content?.parts[0]?.text;
  };
  assert.equal(await replyFor(alternateModel), 'other registry');
  assert.equal(await replyFor(sharedName), 'worker registry');

  // Use a different built-in in each direction because ADK caches resolved names.
  const builtIn = workerFormat === 'esm' ? 'Gemini' : 'ApigeeLlm';
  const builtInModel = workerFormat === 'esm' ? 'gemini-2.5-flash' : 'apigee/gemini-2.5-flash';
  const WorkerBuiltIn = (await load('@google/adk'))[builtIn];
  const OtherBuiltIn = (await loadOther('@google/adk'))[builtIn];
  const stockGenerate = WorkerBuiltIn.prototype.generateContentAsync;
  WorkerBuiltIn.prototype.generateContentAsync = async function* () {
    throw new Error('Smoke test reached the stock model');
  };
  try {
    await registerModel(loadOther, OtherBuiltIn.supportedModels, 'built-in override from other registry');
    assert.equal(await replyFor(builtInModel), 'built-in override from other registry');
  } finally {
    WorkerBuiltIn.prototype.generateContentAsync = stockGenerate;
  }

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
