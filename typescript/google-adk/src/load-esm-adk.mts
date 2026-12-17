// Use the native import condition and ADK's UUID resolver from CommonJS.
export function loadAlternateAdk(): Promise<Pick<typeof import('@google/adk'), 'LLMRegistry' | 'MCPToolset'>> {
  return import('#google-adk-runtime');
}
