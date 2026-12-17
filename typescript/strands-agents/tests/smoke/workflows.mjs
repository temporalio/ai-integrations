import { TemporalAgent } from '@temporalio/strands-agents';

export async function smokeWorkflow() {
  const agent = new TemporalAgent({
    printer: false,
    activityOptions: { startToCloseTimeout: '20 seconds' },
  });
  const result = await agent.invoke('Hello');
  return result.toString();
}
