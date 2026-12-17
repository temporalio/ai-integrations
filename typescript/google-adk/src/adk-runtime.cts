// Node resolves ADK's undeclared UUID dependency through the CommonJS loader.
import './adk-uuid-resolution.cjs';
export * from '@google/adk';
export { loadAlternateAdk } from './load-esm-adk.mjs';
