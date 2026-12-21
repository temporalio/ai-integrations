/**
 * Nexus services for the Nexus-backed MCP tests. The Worker that runs the caller
 * Workflows also serves these.
 */

import * as nexus from 'nexus-rpc';
import { z } from 'zod';
import { startWorkflow, WorkflowRunOperationHandler } from '@temporalio/nexus';
import { serviceHandler, tool } from '@temporalio/nexus-mcp';

export interface ForecastInput {
  city: string;
}

export interface Forecast {
  city: string;
  forecast: string;
}

const weatherService = nexus.service('Weather', {
  getForecast: nexus.operation<ForecastInput, Forecast>(),
  slowForecast: nexus.operation<ForecastInput, Forecast>(),
  failForecast: nexus.operation<ForecastInput, Forecast>(),
});

const ForecastInputSchema = z.object({ city: z.string().describe('The city.') });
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
      // An asynchronous operation backed by a Workflow that waits for a signal.
      handler: new WorkflowRunOperationHandler<ForecastInput, Forecast>(
        async (ctx, input) =>
          await startWorkflow(ctx, 'nexusForecastBackingWorkflow', {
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

/** A hand-written list_tools operation, for tool lists the authoring helpers refuse to build. */
function listOnlyHandler(name: string, tools: unknown[]): nexus.ServiceHandler<any> {
  const service = nexus.service(name, { list_tools: nexus.operation<null, unknown>() });
  return nexus.serviceHandler(service, { list_tools: async () => ({ tools }) });
}

/** list_tools returns a tool named list_tools. */
export const reservedToolsHandler = listOnlyHandler('ReservedTools', [
  { name: 'list_tools', inputSchema: { type: 'object', properties: {} } },
]);

/** list_tools returns a tool whose description is not a string. */
export const badDescriptionHandler = listOnlyHandler('BadDescription', [
  { name: 'lookup', description: 42, inputSchema: { type: 'object', properties: {} } },
]);

/** list_tools returns a tool whose required list is not an array of strings. */
export const badRequiredHandler = listOnlyHandler('BadRequired', [
  { name: 'lookup', inputSchema: { type: 'object', properties: {}, required: 'city' } },
]);

/** list_tools returns a schema ADK cannot convert: a `type` array with an entry ADK cannot read. */
export const badSchemaHandler = listOnlyHandler('BadSchema', [
  { name: 'lookup', inputSchema: { type: 'object', properties: { city: { anyOf: 'string' } } } },
]);

/** list_tools returns a valid tool and a tool whose schema ADK cannot convert. */
export const mixedToolsHandler = listOnlyHandler('MixedTools', [
  { name: 'good', inputSchema: { type: 'object', properties: { city: { type: 'string' } } } },
  { name: 'bad', description: 42, inputSchema: { type: 'object', properties: { city: { anyOf: 'string' } } } },
]);

const imageToolsService = nexus.service('ImageTools', {
  list_tools: nexus.operation<null, unknown>(),
  screenshot: nexus.operation<unknown, unknown>(),
});

/** A hand-written service with one tool that returns an MCP image result. */
export const imageToolsHandler = nexus.serviceHandler(imageToolsService, {
  list_tools: async () => ({
    tools: [{ name: 'screenshot', description: 'Take a screenshot.', inputSchema: { type: 'object', properties: {} } }],
  }),
  // The resultFormat marker tells NexusMCPClient that the value is an MCP tool result.
  screenshot: async () => ({
    content: [{ type: 'image', data: 'aGVsbG8=', mimeType: 'image/png' }],
    _meta: { 'io.temporal/resultFormat': 'mcp' },
  }),
});

export const nexusServices = [
  weatherHandler,
  reservedToolsHandler,
  badDescriptionHandler,
  badRequiredHandler,
  badSchemaHandler,
  mixedToolsHandler,
  imageToolsHandler,
];
