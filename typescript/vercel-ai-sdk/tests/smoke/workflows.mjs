import { temporalProvider } from '@temporalio/vercel-ai-sdk/workflow';

export async function smokeWorkflow() {
  const model = temporalProvider.languageModel('smoke-model');
  const result = await model.doGenerate({ prompt: [] });
  return result.content[0].text;
}
