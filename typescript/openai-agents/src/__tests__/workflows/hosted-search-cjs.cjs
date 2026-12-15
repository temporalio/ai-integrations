const { Agent } = require('@openai/agents-core');
const { webSearchTool } = require('@openai/agents-openai');
const { TemporalOpenAIRunner } = require('@temporalio/openai-agents/workflow');

exports.hostedSearchWorkflow = async function hostedSearchWorkflow(prompt) {
  const agent = new Agent({
    name: 'Search agent',
    model: 'gpt-4o-mini',
    tools: [webSearchTool()],
  });
  const result = await new TemporalOpenAIRunner().run(agent, prompt);
  return result.finalOutput ?? '';
};
