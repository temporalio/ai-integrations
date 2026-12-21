// Node resolves ADK's undeclared UUID dependency through the CommonJS loader.
import './adk-uuid-resolution.cjs';
import type { AlternateAdk } from './adk-runtime-types.js';

export * from '@google/adk';

export function loadAlternateAdk(): Promise<AlternateAdk> {
  return import('#google-adk-runtime');
}
