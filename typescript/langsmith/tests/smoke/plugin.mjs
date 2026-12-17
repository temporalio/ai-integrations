import assert from 'node:assert/strict';

export async function createPlugin(load) {
  process.env.LANGSMITH_TRACING = 'false';
  const { LangSmithPlugin } = await load('@temporalio/langsmith');
  return new LangSmithPlugin();
}

export async function verifyMixedFormat(load, loadOther) {
  const { LangSmithPlugin } = await load('@temporalio/langsmith');
  const { traceable } = await loadOther('langsmith/traceable');
  const projectName = 'mixed-loader-smoke';
  const createdProjects = [];
  const client = {
    async createRun(run) { createdProjects.push(run.session_name); },
    async updateRun() {},
  };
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
    assert.deepEqual(createdProjects, [projectName]);
  } finally {
    process.env.LANGSMITH_TRACING = 'false';
  }
}
