import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { NativeConnection, Worker } from '@temporalio/worker';

export async function createPlugin(load) {
  process.env.LANGSMITH_TRACING = 'false';
  const { LangSmithPlugin } = await load('@temporalio/langsmith');
  return new LangSmithPlugin();
}

export async function verifyMixedFormat(load, loadOther, env, workerFormat) {
  const { LangSmithPlugin } = await load('@temporalio/langsmith');
  const { LangSmithPlugin: ConnectionPlugin } = await loadOther('@temporalio/langsmith');
  const { Client } = await loadOther('langsmith');
  const { traceable } = await loadOther('langsmith/traceable');
  const projectName = 'mixed-loader-smoke';
  const created = [];
  const client = new Client();
  client.createRun = async (run) => { created.push(run); };
  client.updateRun = async () => {};
  client.awaitPendingTraceBatches = async () => {};
  process.env.LANGSMITH_TRACING = 'true';
  try {
    const plugin = new LangSmithPlugin({ client, projectName, addTemporalRuns: false });
    const { interceptors } = plugin.configureWorker({ taskQueue: 'mixed-loader-smoke' });
    const { inbound } = interceptors.activity[0]({});
    const activity = traceable(async () => 'smoke reply', {
      name: 'mixed-loader-activity',
      on_start(run) {
        assert.ok(run?.client === client, 'uses the Worker plugin client');
        assert.equal(run.project_name, projectName);
        assert.equal(run.parent_run, undefined);
      },
    });
    assert.equal(await inbound.execute({ args: [], headers: {} }, () => activity()), 'smoke reply');
    assert.deepEqual(created.splice(0).map((run) => run.session_name), [projectName]);

    const options = { client, projectName, addTemporalRuns: true };
    const workerPlugin = new LangSmithPlugin(options);
    const connectionPlugin = new ConnectionPlugin(options);
    const workflowsPath = fileURLToPath(new URL('./workflows.mjs', import.meta.url));
    const bundle = workerPlugin.configureBundler(connectionPlugin.configureBundler({ workflowsPath }));
    assert.equal(bundle.workflowInterceptorModules.length, 1);

    const taskQueue = `langsmith-mixed-workflow-${workerFormat}-${process.pid}`;
    const connection = await NativeConnection.connect({ address: env.address, plugins: [connectionPlugin] });
    try {
      const worker = await Worker.create({ connection, workflowsPath, taskQueue, plugins: [workerPlugin] });
      await worker.runUntil(() => env.client.workflow.execute('smokeWorkflow', {
        taskQueue,
        workflowId: taskQueue,
        workflowExecutionTimeout: '30 seconds',
      }));
      assert.equal(created.filter((run) => run.name === 'RunWorkflow:smokeWorkflow').length, 1);
    } finally {
      await connection.close();
    }
  } finally {
    process.env.LANGSMITH_TRACING = 'false';
  }
}
