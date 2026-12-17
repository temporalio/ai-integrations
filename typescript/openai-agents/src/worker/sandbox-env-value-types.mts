import { registerWorkerEnvValueType } from '../common/worker-env-vars.js';
import { requireFromPlugin } from '../node-require.cjs';

let registration: Promise<void> | undefined;

async function register(): Promise<void> {
  const commonJsSdk = requireFromPlugin('@openai/agents-core/sandbox') as typeof import('@openai/agents-core/sandbox');
  registerWorkerEnvValueType(commonJsSdk);
  registerWorkerEnvValueType(await import('@openai/agents-core/sandbox'));
}

// A backend may copy the manifest with either SDK build. Keep native import conditions even in the CommonJS Worker.
export function registerWorkerEnvValueTypes(): Promise<void> {
  return (registration ??= register());
}
