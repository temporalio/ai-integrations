export async function createPlugin(load) {
  process.env.LANGSMITH_TRACING = 'false';
  const { LangSmithPlugin } = await load('@temporalio/langsmith');
  return new LangSmithPlugin();
}
