import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { TestWorkflowEnvironment } from '@temporalio/testing';
import { bundleWorkflowCode, DefaultLogger, Runtime, Worker } from '@temporalio/worker';
import ts from 'typescript';
import * as smoke from './plugin.mjs';

const [name, version] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const esmWorkflow = new URL('./workflows.mjs', import.meta.url);
const cjsWorkflow = new URL('./workflows.cjs', import.meta.url);
const { outputText } = ts.transpileModule(readFileSync(esmWorkflow, 'utf8'), {
  fileName: 'workflows.ts',
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
});
writeFileSync(cjsWorkflow, outputText);

Runtime.install({ logger: new DefaultLogger('WARN') });
const address = process.env.TEMPORAL_TEST_ADDRESS;
const env = address
  ? await TestWorkflowEnvironment.createFromExistingServer({ address })
  : await TestWorkflowEnvironment.createLocal();
const loaders = { esm: (specifier) => import(specifier), cjs: require };
try {
  for (const [workerFormat, load] of Object.entries(loaders)) {
    const loadOther = workerFormat === 'esm' ? loaders.cjs : loaders.esm;
    if (smoke.createOptions) {
      const options = smoke.createOptions();
      const workerPlugin = await smoke.createPlugin(load, options);
      const connectionPlugin = await smoke.createPlugin(loadOther, options);
      const configured = workerPlugin.configureWorker({ taskQueue: 'smoke-registration' });
      assert.doesNotThrow(() => connectionPlugin.configureWorker(configured));
      const conflicting = await smoke.createPlugin(loadOther, smoke.createOptions());
      assert.throws(() => conflicting.configureWorker(configured), /Duplicate registration of Activity/);
    }
    await smoke.verifyMixedFormat?.(load, loadOther, env, workerFormat);
    for (const [workflowFormat, path] of [['esm', esmWorkflow], ['cjs', cjsWorkflow]]) {
      const plugin = await smoke.createPlugin(load);
      assert.equal(plugin.version, version);
      const plugins = [plugin];
      const taskQueue = `${name}-smoke-${workerFormat}-${workflowFormat}-${process.pid}`;
      const workflowBundle = await bundleWorkflowCode({
        workflowsPath: fileURLToPath(path),
        plugins,
        logger: new DefaultLogger('WARN'),
      });
      const worker = await Worker.create({ connection: env.nativeConnection, workflowBundle, taskQueue, plugins });
      const result = await worker.runUntil(
        env.client.workflow.execute('smokeWorkflow', {
          taskQueue,
          workflowId: taskQueue,
          workflowExecutionTimeout: '30 seconds',
        })
      );
      assert.equal(result, 'smoke reply');
    }
  }
} finally {
  await env.teardown();
}
