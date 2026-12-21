/** Scoped LangSmith defaults for worker handlers with no propagated parent. */

import { AsyncLocalStorage } from 'node:async_hooks';
import type { RunTree, RunTreeConfig } from 'langsmith/run_trees';
import { AsyncLocalStorageProviderSingleton } from 'langsmith/singletons/traceable';
import { requireFromPlugin } from './node-require.cjs';
import { patchRunTree, type RunTreeOverrides } from './run-tree.js';
import type { EmitterConfig } from './sinks.js';

// Either plugin build can enter the scope, and either LangSmith build can create the handler's run.
const defaultsKey = Symbol.for('@temporalio/langsmith.workerRunTreeDefaults');
type WorkerRunTreeDefaults = { context: AsyncLocalStorage<EmitterConfig>; patched: WeakSet<typeof RunTree> };
const scope = globalThis as typeof globalThis & { [defaultsKey]?: WorkerRunTreeDefaults };
const { context, patched } = (scope[defaultsKey] ??= {
  context: new AsyncLocalStorage<EmitterConfig>(),
  patched: new WeakSet<typeof RunTree>(),
});
let installation: Promise<void> | undefined;

export const WORKER_RUN_TREE_OVERRIDES: RunTreeOverrides = {
  statics: {
    getSharedClient: (original) =>
      function (this: typeof RunTree, ...args: unknown[]) {
        return context.getStore()?.client ?? original.apply(this, args);
      },
  },
  methods: {
    _resolveAddressing: (original) =>
      function (this: RunTree, config: RunTreeConfig, ...args: unknown[]) {
        const defaults = context.getStore();
        if (!defaults) return original.call(this, config, ...args);
        this.replicas ??= defaults.replicas;
        // Explicit destinations and native child inheritance outrank the plugin.
        const selected = config.project_name || config.address != null
          ? config
          : { ...config, project_name: defaults.projectName, address: defaults.address };
        return original.call(this, selected, ...args);
      },
  },
};

async function installDefaults(): Promise<void> {
  const { RunTree: commonJsRunTree } = requireFromPlugin('langsmith/run_trees') as typeof import('langsmith/run_trees');
  // The two builds have identical methods but distinct private fields in their declarations.
  const { RunTree: esmRunTree } = (await import('langsmith/run_trees')) as unknown as typeof import('langsmith/run_trees');
  const constructors = [...new Set([commonJsRunTree, esmRunTree])].filter((runTree) => !patched.has(runTree));
  patchRunTree(WORKER_RUN_TREE_OVERRIDES, constructors);
  for (const runTree of constructors) patched.add(runTree);
}

/** Supply native roots with defaults without installing an ambient RunTree. */
export async function withRunTreeDefaults<T>(config: EmitterConfig, fn: () => T): Promise<T> {
  await (installation ??= installDefaults());
  const storage = AsyncLocalStorageProviderSingleton.getInstance() as {
    run<T>(store: undefined, fn: () => T): T;
  };
  return context.run(config, () => storage.run(undefined, fn));
}
