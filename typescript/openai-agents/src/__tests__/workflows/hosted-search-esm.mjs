import { Agent } from '@openai/agents-core';
import { webSearchTool } from '@openai/agents-openai';
import { TemporalOpenAIRunner } from '@temporalio/openai-agents/workflow';

export async function hostedSearchWorkflow(prompt) {
  const agent = new Agent({
    name: 'Search agent',
    model: 'gpt-4o-mini',
    tools: [webSearchTool()],
  });
  const result = await new TemporalOpenAIRunner().run(agent, prompt);
  return result.finalOutput ?? '';
}
