import { LLMRegistry } from '@google/adk';
import { TemporalModel } from '@temporalio/google-adk/workflow';

export async function smokeWorkflow() {
  if (!(LLMRegistry.newLlm('gemini-2.5-flash') instanceof TemporalModel)) {
    return 'auto-routed model has a different TemporalModel constructor';
  }
  const model = new TemporalModel('smoke-model');
  for await (const response of model.generateContentAsync({ contents: [] })) {
    return response.content?.parts?.[0]?.text;
  }
}
