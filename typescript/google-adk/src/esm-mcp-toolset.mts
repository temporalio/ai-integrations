// Uses the import condition (and ADK's UUID resolver) from a CommonJS Worker.
export async function alternateMcpToolset(): Promise<typeof import('@google/adk').MCPToolset> {
  return (await import('#google-adk-runtime')).MCPToolset;
}
