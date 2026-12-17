// Keeps the native import conditions when called from the CommonJS build.
export async function loadEsmErrorTypes() {
  const [{ UserError }, { SandboxError, SandboxMountError }] = await Promise.all([
    import('@openai/agents-core'),
    import('@openai/agents-core/sandbox'),
  ]);
  return { UserError, SandboxError, SandboxMountError };
}
