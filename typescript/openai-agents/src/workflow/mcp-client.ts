import type { MCPServer } from '@openai/agents-core';
import type { Duration, RetryPolicy } from '@temporalio/common';
import { proxyActivities } from '@temporalio/workflow';
import {
  MCP_CALL_TOOL_SUFFIX,
  MCP_LIST_TOOLS_SUFFIX,
  MCP_STATELESS_SUFFIX,
  type McpServerHandleOptions,
} from '../common/mcp-types.js';

export interface StatelessMcpServerOptions extends McpServerHandleOptions {
  cacheToolsList?: boolean;
  startToCloseTimeout?: Duration;
  heartbeatTimeout?: Duration;
  taskQueue?: string;
  retryPolicy?: RetryPolicy;
  factoryArgument?: unknown;
}

export function statelessMcpServer(name: string, options?: StatelessMcpServerOptions): MCPServer {
  const activities = proxyActivities<Record<string, (...args: any[]) => Promise<any>>>({
    startToCloseTimeout: options?.startToCloseTimeout ?? '1 minute',
    heartbeatTimeout: options?.heartbeatTimeout,
    taskQueue: options?.taskQueue,
    retry: options?.retryPolicy,
  });

  const internalName = `${name}${MCP_STATELESS_SUFFIX}`;
  const listToolsActivityName = `${internalName}${MCP_LIST_TOOLS_SUFFIX}`;
  const callToolActivityName = `${internalName}${MCP_CALL_TOOL_SUFFIX}`;

  let cachedTools: any[] | undefined;
  const shouldCache = options?.cacheToolsList ?? true;
  // What the agent SDK sees. Assigning `cacheToolsList` changes only this, as it did before.
  let sdkCache = shouldCache;
  const factoryArg = options?.factoryArgument;

  return {
    // The agent SDK caches the filtered list, so with a filter only this handle caches, and the
    // agent filters every listing.
    get cacheToolsList() {
      return sdkCache && !this.toolFilter;
    },
    set cacheToolsList(value: boolean) {
      sdkCache = value;
    },
    toolFilter: options?.toolFilter,
    toolMetaResolver: options?.toolMetaResolver,
    get name() {
      return name;
    },
    async connect() {
      // No-op — connections are managed in Activities
    },
    async close() {},
    async listTools() {
      if (shouldCache && cachedTools) {
        return cachedTools;
      }
      const tools = await activities[listToolsActivityName]!(
        factoryArg !== undefined ? { factoryArgument: factoryArg } : undefined
      );
      if (shouldCache) {
        cachedTools = tools;
      }
      return tools;
    },
    async callTool(toolName: string, args: Record<string, unknown> | null, meta?: Record<string, unknown> | null) {
      return activities[callToolActivityName]!({
        toolName,
        args,
        ...(meta != null ? { meta } : {}),
        ...(factoryArg !== undefined ? { factoryArgument: factoryArg } : {}),
      });
    },
    async invalidateToolsCache() {
      cachedTools = undefined;
    },
  };
}
