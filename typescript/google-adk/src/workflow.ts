/**
 * Workflow-safe API for the Google ADK Temporal plugin — importable from
 * Workflow code running in the V8 sandbox.
 *
 * @module
 */

// Install the Workflow-sandbox polyfills before ADK runs in the bundle.
// eslint-disable-next-line import/no-unassigned-import
import './load-polyfills.js';

export { TemporalModel } from './model.js';
export type { TemporalModelOptions } from './model.js';

export { markModelFailureHandled } from './absorbed-failure.js';

export { TemporalMCPToolset, loadMcpResourceTool } from './mcp.js';
export type {
  TemporalMCPToolsetOptions,
  MCPToolsetFactory,
  MCPRequireConfirmation,
  LoadMcpResourceToolOptions,
  MCPResourceContents,
} from './mcp.js';

export { activityAsTool } from './tools.js';
export type { ActivityAsToolOptions, ActivityRequireConfirmation } from './tools.js';

export { activityNode } from './nodes.js';
export type { ActivityNodeOptions } from './nodes.js';

export { pendingHitlRequests, hitlInputResponse, hitlConfirmationResponse } from './hitl.js';
export type { HitlRequest, HitlInputRequest, HitlConfirmationRequest, HitlConfirmation } from './hitl.js';

export {
  ADK_RUNTIME_FAILURE_TYPES,
  DYNAMIC_NODE_FAIL_FAILURE_TYPE,
  HITL_RESPONSE_FAILURE_TYPE,
  INTENT_MISMATCH_FAILURE_TYPE,
  INVOCATION_ABORTED_FAILURE_TYPE,
  MCP_ERROR_FAILURE_TYPE,
  MCP_RESOURCES_UNSUPPORTED_FAILURE_TYPE,
  MCP_TOOL_NOT_FOUND_FAILURE_TYPE,
  MCP_TOOLSET_FACTORY_TYPE_FAILURE_TYPE,
  MODEL_ERROR_FAILURE_TYPE,
  NODE_REPORTED_FAILURE_TYPE,
  NODE_SCHEMA_VALIDATION_FAILURE_TYPE,
  NODE_TIMEOUT_FAILURE_TYPE,
  STATE_SCHEMA_FAILURE_TYPE,
  STREAM_ERROR_FAILURE_TYPE,
  STREAMING_TOPIC_REQUIRED_FAILURE_TYPE,
  UNSUPPORTED_FAILURE_TYPE,
} from './error-types.js';
