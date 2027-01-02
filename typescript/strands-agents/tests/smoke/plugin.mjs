import { Model } from '@strands-agents/sdk';

class LocalModel extends Model {
  updateConfig() {}
  getConfig() {
    return {};
  }
  async *stream(messages) {
    yield { type: 'modelMessageStartEvent', role: 'assistant' };
    if (messages.length === 1) {
      yield { type: 'modelContentBlockStartEvent', start: { type: 'toolUseStart', name: 'ping', toolUseId: 'call_1' } };
      yield { type: 'modelContentBlockDeltaEvent', delta: { type: 'toolUseInputDelta', input: '{}' } };
      yield { type: 'modelContentBlockStopEvent' };
      yield { type: 'modelMessageStopEvent', stopReason: 'toolUse' };
      return;
    }
    yield { type: 'modelContentBlockStartEvent' };
    yield { type: 'modelContentBlockDeltaEvent', delta: { type: 'textDelta', text: 'smoke reply' } };
    yield { type: 'modelContentBlockStopEvent' };
    yield { type: 'modelMessageStopEvent', stopReason: 'endTurn' };
  }
}

function changingMcpServer() {
  let listed = false;
  return {
    async connect() {},
    async disconnect() {},
    async listTools() {
      const names = listed ? ['ping', 'refreshed'] : ['ping'];
      listed = true;
      return names.map((name) => ({ name, description: name, toolSpec: { inputSchema: { type: 'object' } } }));
    },
    async callTool() {
      return { content: [{ type: 'text', text: 'pong' }], isError: false };
    },
  };
}

export function createOptions() {
  return { models: { local: () => new LocalModel() }, mcpClients: { smoke: changingMcpServer } };
}

export async function createPlugin(load, options = createOptions()) {
  const { StrandsPlugin } = await load('@temporalio/strands-agents');
  return new StrandsPlugin(options);
}
