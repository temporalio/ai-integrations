export async function createPlugin(load) {
  const { GoogleAdkPlugin } = await load('@temporalio/google-adk');
  const { LLMRegistry } = await load('@google/adk');
  const { FakeLlm } = await load('@temporalio/google-adk/testing');
  class SmokeModel extends FakeLlm {
    static supportedModels = ['smoke-model'];

    constructor({ model }) {
      super({ model, responses: [{ content: { role: 'model', parts: [{ text: 'smoke reply' }] } }] });
    }
  }
  LLMRegistry.register(SmokeModel);
  return new GoogleAdkPlugin();
}
