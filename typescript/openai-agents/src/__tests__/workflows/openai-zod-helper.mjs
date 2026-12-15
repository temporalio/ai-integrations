import { zodResponseFormat } from 'openai/helpers/zod';
import { z } from 'zod/v3';

export async function openAIZodHelperWorkflow() {
  return zodResponseFormat(z.object({ answer: z.string() }), 'answer').json_schema.name;
}
