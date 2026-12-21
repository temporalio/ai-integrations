import * as nexus from 'nexus-rpc';
import { z } from 'zod';
import { startWorkflow, WorkflowRunOperationHandler } from '@temporalio/nexus';
import { serviceHandler, tool } from '@temporalio/nexus-mcp';
import type { Forecast } from '../workflows/nexus-mcp';

interface ForecastInput {
  city: string;
  wait?: boolean;
}

const weatherService = nexus.service('Weather', {
  getForecast: nexus.operation<ForecastInput, Forecast>(),
  slowForecast: nexus.operation<ForecastInput, Forecast>(),
  failForecast: nexus.operation<ForecastInput, Forecast>(),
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
  })
);

/** A hand-written service whose list_tools operation returns `tools`. */
function listOnlyHandler(name: string, tools: unknown[]) {
  const service = nexus.service(name, { list_tools: nexus.operation<null, unknown>() });
  return nexus.serviceHandler(service, { list_tools: async () => ({ tools }) });
}

const objectSchema = { type: 'object', properties: {} };

/** The authoring helpers refuse these lists, so hand-written services return them. */
export const invalidListHandlers = [
  listOnlyHandler('ReservedTools', [{ name: 'list_tools', inputSchema: objectSchema }]),
  listOnlyHandler('DuplicateTools', [
    { name: 'getForecast', inputSchema: objectSchema },
    { name: 'getForecast', inputSchema: objectSchema },
  ]),
  listOnlyHandler('BadName', [{ name: 'get.forecast', inputSchema: objectSchema }]),
  listOnlyHandler('NormalizedNames', [
    { name: 'get-forecast', inputSchema: objectSchema },
    { name: 'get_forecast', inputSchema: objectSchema },
  ]),
  listOnlyHandler('BadDescription', [{ name: 'getForecast', description: 5, inputSchema: objectSchema }]),
  listOnlyHandler('BadRequired', [{ name: 'getForecast', inputSchema: { type: 'object', required: 'city' } }]),
];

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
        description: 'Take a screenshot.',
        inputSchema: objectSchema,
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
