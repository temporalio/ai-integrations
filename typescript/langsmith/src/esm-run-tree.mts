// Keep the native import condition when called from the CommonJS Worker.
export async function loadEsmRunTree(): Promise<typeof import('langsmith/run_trees').RunTree> {
  return (await import('langsmith/run_trees')).RunTree;
}
