import type { APIError } from 'openai';
import { requireFromPlugin } from '../node-require.cjs';

/** The OpenAI SDK has distinct APIError constructors under the require and import conditions. */
export async function asOpenAIAPIError(error: unknown): Promise<APIError | undefined> {
  if (!(error instanceof Error)) return undefined;
  const { APIError: CommonJSAPIError } = requireFromPlugin('openai') as typeof import('openai');
  if (error instanceof CommonJSAPIError) return error;
  // This .mts module preserves the import condition when called from a CommonJS Worker.
  const { APIError: ESMAPIError } = await import('openai');
  return error instanceof ESMAPIError ? error : undefined;
}
