import { Model } from '@strands-agents/sdk';

class LocalModel extends Model {
  updateConfig() {}
  getConfig() {
    return {};
  }
  async *stream() {
    yield { type: 'modelMessageStartEvent', role: 'assistant' };
    yield { type: 'modelContentBlockStartEvent' };
    yield { type: 'modelContentBlockDeltaEvent', delta: { type: 'textDelta', text: 'smoke reply' } };
    yield { type: 'modelContentBlockStopEvent' };
    yield { type: 'modelMessageStopEvent', stopReason: 'endTurn' };
  }
}

export function createOptions() {
  return { models: { local: () => new LocalModel() } };
}

export async function createPlugin(load, options = createOptions()) {
  const { StrandsPlugin } = await load('@temporalio/strands-agents');
  return new StrandsPlugin(options);
}
