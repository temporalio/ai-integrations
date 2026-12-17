import { Agent } from '@openai/agents-core';
import { TemporalOpenAIRunner } from '@temporalio/openai-agents/workflow';

export async function smokeWorkflow() {
  const agent = new Agent({ name: 'Smoke', model: 'smoke-model' });
  const result = await new TemporalOpenAIRunner().run(agent, 'Hello', { runConfig: { tracingDisabled: true } });
  return result.finalOutput;
}
