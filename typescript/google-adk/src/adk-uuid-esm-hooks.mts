import type { InitializeHook, ResolveHook } from 'node:module';

interface AdkUuidResolution {
  adkRoot: string;
  uuidURL: string;
}

export function isMissingAdkUuid(
  specifier: string,
  parentURL: string | undefined,
  error: unknown,
  adkRoot: string
): boolean {
  return (
    specifier === 'uuid' &&
    parentURL?.startsWith(adkRoot) === true &&
    error instanceof Error &&
    'code' in error &&
    error.code === 'ERR_MODULE_NOT_FOUND'
  );
}

// Node releases without registerHooks run these hooks on a loader thread.
let options: AdkUuidResolution;

export const initialize: InitializeHook<AdkUuidResolution> = (data) => {
  options = data;
};

export const resolve: ResolveHook = async (specifier, context, nextResolve) => {
  try {
    return await nextResolve(specifier, context);
  } catch (error) {
    if (!isMissingAdkUuid(specifier, context.parentURL, error, options.adkRoot)) throw error;
    return nextResolve(options.uuidURL, context);
  }
};
