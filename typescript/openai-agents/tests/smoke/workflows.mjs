import { proxyActivities } from '@temporalio/workflow';
import { Agent } from '@openai/agents-core';
import { TemporalOpenAIRunner } from '@temporalio/openai-agents/workflow';

export async function smokeWorkflow() {
  const agent = new Agent({ name: 'Smoke', model: 'smoke-model' });
  const result = await new TemporalOpenAIRunner().run(agent, 'Hello', { runConfig: { tracingDisabled: true } });
  return result.finalOutput;
}

export async function sandboxSmokeWorkflow() {
  const { 'smoke-sandbox-client-create': create } = proxyActivities({ startToCloseTimeout: '10 seconds' });
  const { state } = await create({});
  const { 'smoke-sandbox-client-resume': resume } = proxyActivities({
    taskQueue: state.taskQueue,
    scheduleToCloseTimeout: '10 seconds',
  });
  const session = await resume({ state });
  return session.state.taskQueue;
}
