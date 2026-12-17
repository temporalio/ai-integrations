export function createOptions() {
  return {
    modelProvider: {
      languageModel: () => ({
        async doGenerate() {
          return {
            content: [{ type: 'text', text: 'smoke reply' }],
            finishReason: { unified: 'stop', raw: 'stop' },
            usage: { inputTokens: { total: 1 }, outputTokens: { total: 1 } },
            warnings: [],
          };
        },
      }),
    },
  };
}

export async function createPlugin(load, options = createOptions()) {
  const { AiSdkPlugin } = await load('@temporalio/vercel-ai-sdk');
  return new AiSdkPlugin(options);
}
