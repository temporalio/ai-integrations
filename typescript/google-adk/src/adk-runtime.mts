import * as nodeModule from 'node:module';
import { isMissingAdkUuid } from './adk-uuid-esm-hooks.mjs';
// Supply ADK's UUID import when an ESM consumer also loads a CommonJS helper.
import './adk-uuid-resolution.cjs';
import { requireFromPlugin } from './node-require.cjs';
import type { AlternateAdk } from './adk-runtime-types.js';

async function loadAdk(): Promise<typeof import('@google/adk')> {
  const adkRoot = new URL('.', import.meta.resolve('@google/adk/package.json')).href;
  // ADK 2.1–2.3 import uuid without declaring it. Both hooks scope the
  // fallback to this ADK installation and preserve normal Node resolution.
  const uuidURL = import.meta.resolve('uuid');
  if (typeof nodeModule.registerHooks !== 'function') {
    nodeModule.register('./adk-uuid-esm-hooks.mjs', import.meta.url, { data: { adkRoot, uuidURL } });
    return import('@google/adk');
  }
  const hook = nodeModule.registerHooks({
    resolve(specifier, context, nextResolve) {
      try {
        return nextResolve(specifier, context);
      } catch (error) {
        if (!isMissingAdkUuid(specifier, context.parentURL, error, adkRoot)) throw error;
        return nextResolve(uuidURL, context);
      }
    },
  });
  try {
    return await import('@google/adk');
  } finally {
    hook.deregister();
  }
}

export type * from '@google/adk';

export const {
  ApigeeLlm,
  BaseLlm,
  BaseNode,
  BaseTool,
  BaseToolset,
  ChromeBuiltInLlm,
  FunctionNode,
  FunctionTool,
  Gemini,
  LLMRegistry,
  MCPSessionManager,
  MCPToolset,
  NodeSchemaValidationError,
  NodeTimeoutError,
  PluginManager,
  REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
  REQUEST_INPUT_FUNCTION_CALL_NAME,
  createEvent,
  getLogger,
  getPendingUserInputRequests,
  isBaseToolset,
  setLogger,
  version,
} = await loadAdk();

export function loadAlternateAdk(): AlternateAdk {
  return requireFromPlugin('./adk-runtime.cjs') as AlternateAdk;
}

export type BaseLlm = import('@google/adk').BaseLlm;
export type BaseNode<TInput = unknown, TOutput = unknown> = import('@google/adk').BaseNode<TInput, TOutput>;
export type BaseTool = import('@google/adk').BaseTool;
export type BaseToolset = import('@google/adk').BaseToolset;
export type MCPSessionManager = import('@google/adk').MCPSessionManager;
export type MCPToolset = import('@google/adk').MCPToolset;
export type PluginManager = import('@google/adk').PluginManager;
