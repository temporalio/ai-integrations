import { TemporalAgent } from '@temporalio/strands-agents';
import { ApplicationFailure } from '@temporalio/workflow';
import { createMcpClient } from './mcp-client.cjs';

export async function smokeWorkflow() {
  const agent = new TemporalAgent({
    printer: false,
    tools: [createMcpClient()],
    activityOptions: { startToCloseTimeout: '20 seconds' },
  });
  const result = await agent.invoke('Hello');
  if (!agent.toolRegistry.list().some((tool) => tool.name === 'refreshed')) {
    throw ApplicationFailure.nonRetryable('The MCP tool list was not refreshed after the tool round');
  }
  return result.toString();
}
