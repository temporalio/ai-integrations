import type { BaseLlmType } from '@google/adk';

export type AdkModelRuntime = Pick<typeof import('@google/adk'), 'LLMRegistry' | 'Gemini' | 'ApigeeLlm'> & {
  // ADK 2.0 does not ship ChromeBuiltInLlm.
  ChromeBuiltInLlm?: BaseLlmType;
};

export type AlternateAdk = AdkModelRuntime & Pick<typeof import('@google/adk'), 'MCPToolset'>;

// Use the native import condition and ADK's UUID resolver from CommonJS.
export function loadAlternateAdk(): Promise<AlternateAdk> {
  return import('#google-adk-runtime');
}
