import { AsyncLocalStorage } from 'node:async_hooks';

export interface SeededIdStore {
  trace?: string;
  span?: string;
}

// Workers may load the plugin and its /otel provider through different module formats.
const seedStorageKey = Symbol.for('@temporalio/openai-agents.seededIds');
const scope = globalThis as typeof globalThis & { [seedStorageKey]?: AsyncLocalStorage<SeededIdStore> };
export const seedsStorage = (scope[seedStorageKey] ??= new AsyncLocalStorage<SeededIdStore>());

/** Scopes `traceSeed`/`spanSeed` for one `tracer.startSpan(...)` call. */
export function withSeededIds<T>(traceSeed: string | undefined, spanSeed: string | undefined, fn: () => T): T {
  return seedsStorage.run({ trace: traceSeed, span: spanSeed }, fn);
}
