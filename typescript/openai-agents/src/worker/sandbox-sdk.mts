import type { Manifest } from '@openai/agents-core/sandbox';
import { registerWorkerEnvValueType } from '../common/worker-env-vars.js';
import { requireFromPlugin } from '../node-require.cjs';

interface SandboxSdk {
  format: 'cjs' | 'esm';
  sandbox: typeof import('@openai/agents-core/sandbox');
  internal: typeof import('@openai/agents-core/sandbox/internal');
}

let loading: Promise<void> | undefined;
let builds: SandboxSdk[] = [];

async function load(): Promise<void> {
  const [sandbox, internal] = await Promise.all([
    import('@openai/agents-core/sandbox'),
    import('@openai/agents-core/sandbox/internal'),
  ]);
  const commonJs: SandboxSdk = {
    format: 'cjs',
    sandbox: requireFromPlugin('@openai/agents-core/sandbox') as SandboxSdk['sandbox'],
    internal: requireFromPlugin('@openai/agents-core/sandbox/internal') as SandboxSdk['internal'],
  };
  const nativeEsm: SandboxSdk = { format: 'esm', sandbox, internal };
  registerWorkerEnvValueType(commonJs.sandbox);
  registerWorkerEnvValueType(nativeEsm.sandbox);
  builds = [commonJs, nativeEsm];
}

// Keep native import conditions even in a CommonJS Worker.
export function loadSandboxSdkBuilds(): Promise<void> {
  return (loading ??= load());
}

export function findSandboxSdkForManifest(manifest: Manifest): SandboxSdk | undefined {
  return builds.find(({ sandbox }) => manifest instanceof sandbox.Manifest);
}

export function findSandboxSdkByFormat(format: unknown): SandboxSdk | undefined {
  return builds.find((sdk) => sdk.format === format);
}

export function findOtherSandboxSdk(ManifestType: typeof Manifest): SandboxSdk | undefined {
  return builds.find(({ sandbox }) => sandbox.Manifest !== ManifestType);
}

export function isUnregisteredSandboxReference(error: unknown): error is TypeError {
  // The Agents SDK reports a missing registration as a TypeError without an error code.
  return error instanceof TypeError && error.message.startsWith('Unknown environment value reference type "');
}
