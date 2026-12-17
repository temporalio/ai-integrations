import { Usage } from '@openai/agents-core';

export async function createPlugin(load) {
  const { OpenAIAgentsPlugin } = await load('@temporalio/openai-agents');
  return new OpenAIAgentsPlugin({
    modelProvider: {
      getModel: () => ({
        async getResponse() {
          return {
            usage: new Usage({ requests: 1, inputTokens: 1, outputTokens: 1, totalTokens: 2 }),
            output: [{
              type: 'message',
              id: 'smoke',
              role: 'assistant',
              content: [{ type: 'output_text', text: 'smoke reply' }],
              status: 'completed',
            }],
          };
        },
      }),
    },
  });
}
