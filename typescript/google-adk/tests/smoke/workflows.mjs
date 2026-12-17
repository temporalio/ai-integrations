import { TemporalModel } from '@temporalio/google-adk/workflow';

export async function smokeWorkflow() {
  const model = new TemporalModel('smoke-model');
  for await (const response of model.generateContentAsync({ contents: [] })) {
    return response.content?.parts?.[0]?.text;
  }
}
