import * as nexus from 'nexus-rpc';
import { z } from 'zod';
import { startWorkflow, WorkflowRunOperationHandler } from '@temporalio/nexus';
import { serviceHandler, tool } from '@temporalio/nexus-mcp';
import type { Forecast } from '../workflows/ai-sdk';

interface ForecastInput {
  city: string;
  wait?: boolean;
}

export const weatherService = nexus.service('Weather', {
  getForecast: nexus.operation<ForecastInput, Forecast>(),
  slowForecast: nexus.operation<ForecastInput, Forecast>(),
  failForecast: nexus.operation<ForecastInput, Forecast>(),
  binaryForecast: nexus.operation<ForecastInput, Uint8Array>(),
});

const ForecastInputSchema = z.object({ city: z.string(), wait: z.boolean().optional() });
const ForecastSchema = z.object({ city: z.string(), forecast: z.string() });

/** A Nexus service handler whose operations are MCP tools, built with the authoring helpers. */
export const weatherHandler = serviceHandler(
  nexus.serviceHandler(weatherService, {
    getForecast: tool({
      handler: async (_ctx, input) => ({ city: input.city, forecast: 'sun' }),
      description: 'Get the forecast for a city.',
      inputSchema: ForecastInputSchema,
      outputSchema: ForecastSchema,
    }),
    slowForecast: tool({
      // An asynchronous operation backed by a Workflow.
      handler: new WorkflowRunOperationHandler<ForecastInput, Forecast>(
        async (ctx, input) =>
          await startWorkflow(ctx, 'forecastBackingWorkflow', {
            workflowId: `forecast-${ctx.requestId}`,
            args: [input],
          })
      ),
      description: 'Get the forecast for a city from a long-running Workflow.',
      inputSchema: ForecastInputSchema,
      outputSchema: ForecastSchema,
    }),
    failForecast: tool({
      handler: async () => {
        throw new nexus.HandlerError('BAD_REQUEST', 'unknown city');
      },
      description: 'Always fails.',
      inputSchema: ForecastInputSchema,
    }),
    binaryForecast: tool({
      handler: async () => new Uint8Array([1, 2, 3]),
      description: 'Returns bytes, which have no JSON form.',
      inputSchema: ForecastInputSchema,
    }),
  })
);

/**
 * A hand-written service whose list_tools returns a tool named list_tools. The authoring helpers
 * refuse that name, so a custom service is the only way to get it.
 */
const reservedToolsService = nexus.service('ReservedTools', {
  list_tools: nexus.operation<null, unknown>(),
});

export const reservedToolsHandler = nexus.serviceHandler(reservedToolsService, {
  list_tools: async () => ({ tools: [{ name: 'list_tools', inputSchema: { type: 'object', properties: {} } }] }),
});

const duplicateToolsService = nexus.service('DuplicateTools', {
  list_tools: nexus.operation<null, unknown>(),
});

/** A hand-written list_tools operation that returns one tool name twice. */
export const duplicateToolsHandler = nexus.serviceHandler(duplicateToolsService, {
  list_tools: async () => ({
    tools: [
      { name: 'getForecast', inputSchema: { type: 'object', properties: {} } },
      { name: 'getForecast', inputSchema: { type: 'object', properties: {} } },
    ],
  }),
});

const imageToolsService = nexus.service('ImageTools', {
  list_tools: nexus.operation<null, unknown>(),
  screenshot: nexus.operation<unknown, unknown>(),
});

/** A hand-written service with one tool that returns an MCP image result. */
export const imageToolsHandler = nexus.serviceHandler(imageToolsService, {
  list_tools: async () => ({
    tools: [
      {
        name: 'screenshot',
        title: 'Screenshot',
        description: 'Take a screenshot.',
        inputSchema: { type: 'object', properties: {} },
        annotations: { readOnlyHint: true },
      },
    ],
  }),
  // The resultFormat marker tells NexusMCPClient that the value is an MCP tool result.
  screenshot: async () => ({
    content: [{ type: 'image', data: 'aGVsbG8=', mimeType: 'image/png' }],
    _meta: { 'io.temporal/resultFormat': 'mcp' },
  }),
});
