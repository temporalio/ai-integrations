import { registerHooks } from 'node:module';
// Supply ADK's UUID import when an ESM consumer also loads a CommonJS helper.
import './adk-uuid-resolution.cjs';
import { requireFromPlugin } from './node-require.cjs';
import type { AlternateAdk } from './load-esm-adk.mjs';

async function loadAdk(): Promise<typeof import('@google/adk')> {
  const adkRoot = new URL('.', import.meta.resolve('@google/adk/package.json')).href;
  // ADK 2.1–2.3 import uuid without declaring it. Scope the fallback to this
  // ADK installation while Node links the native ESM build.
  const hook = registerHooks({
    resolve(specifier, context, nextResolve) {
      try {
        return nextResolve(specifier, context);
      } catch (error) {
        if (
          specifier !== 'uuid' ||
          !context.parentURL?.startsWith(adkRoot) ||
          !(error instanceof Error) ||
          !('code' in error) ||
          error.code !== 'ERR_MODULE_NOT_FOUND'
        ) {
          throw error;
        }
        return nextResolve(import.meta.resolve('uuid'), context);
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
