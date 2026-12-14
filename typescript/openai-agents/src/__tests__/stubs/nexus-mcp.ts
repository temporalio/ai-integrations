import * as nexus from 'nexus-rpc';
import * as z from 'zod';
import { startWorkflow, WorkflowRunOperationHandler } from '@temporalio/nexus';
import { serviceHandler, tool } from '@temporalio/nexus-mcp';

const CityInput = z.object({ city: z.string() });
type CityInput = z.infer<typeof CityInput>;
const Forecast = z.object({ forecast: z.string() });
type Forecast = z.infer<typeof Forecast>;

// Must match SERVICE in workflows/nexus-mcp.ts.
export const nexusMcpWeatherService = nexus.service('nexusMcpWeather', {
  get_weather: nexus.operation<CityInput, Forecast>(),
  long_forecast: nexus.operation<CityInput, Forecast>(),
  fail_tool: nexus.operation<null, string>(),
  blocked_tool: nexus.operation<null, string>(),
  not_a_tool: nexus.operation<null, string>(),
});

/** The ID of the Workflow that backs the `blocked_tool` operation with this request ID. */
export function blockedWorkflowId(requestId: string): string {
  return `blocked-${requestId}`;
}

export const nexusMcpWeatherHandler = serviceHandler(
  nexus.serviceHandler(nexusMcpWeatherService, {
    get_weather: tool({
      handler: async (_ctx, input: CityInput) => ({ forecast: `Sunny in ${input.city}` }),
      description: 'Get the weather for a city.',
      inputSchema: CityInput,
      outputSchema: Forecast,
    }),
    long_forecast: tool({
      handler: new WorkflowRunOperationHandler<CityInput, Forecast>(
        async (ctx, input) =>
          await startWorkflow(ctx, 'nexusMcpLongForecastWorkflow', {
            workflowId: `long-forecast-${ctx.requestId}`,
            args: [input],
          })
      ),
      description: 'Get the forecast for next week. Runs as a Workflow.',
      inputSchema: CityInput,
      outputSchema: Forecast,
    }),
    fail_tool: tool({
      handler: async () => {
        throw new nexus.HandlerError('BAD_REQUEST', 'the weather service is down');
      },
      description: 'Always fails.',
      inputSchema: z.null(),
    }),
    blocked_tool: tool({
      handler: new WorkflowRunOperationHandler<null, string>(
        async (ctx) => await startWorkflow(ctx, 'nexusMcpBlockedWorkflow', { workflowId: blockedWorkflowId(ctx.requestId) })
      ),
      description: 'Never completes.',
      inputSchema: z.null(),
    }),
    not_a_tool: async () => 'hidden',
  })
);

// Must match DUPLICATE_TOOLS_SERVICE in workflows/nexus-mcp.ts.
const duplicateToolsService = nexus.service('nexusMcpDuplicateTools', {
  list_tools: nexus.operation<null, unknown>(),
});

/** A hand-written list_tools operation that returns one tool name twice. */
export const duplicateToolsHandler = nexus.serviceHandler(duplicateToolsService, {
  list_tools: async () => ({
    tools: [
      { name: 'get_weather', inputSchema: { type: 'object', properties: {} } },
      { name: 'get_weather', inputSchema: { type: 'object', properties: {} } },
    ],
  }),
});

// Must match RESERVED_TOOL_SERVICE in workflows/nexus-mcp.ts.
const reservedToolService = nexus.service('nexusMcpReservedTool', {
  list_tools: nexus.operation<null, unknown>(),
});

/** A hand-written list_tools operation that lists a tool named list_tools. NexusMCPServer refuses the list. */
export const reservedToolHandler = nexus.serviceHandler(reservedToolService, {
  list_tools: async () => ({ tools: [{ name: 'list_tools', inputSchema: { type: 'object', properties: {} } }] }),
});

// Must match MALFORMED_TOOL_SERVICE in workflows/nexus-mcp.ts.
const malformedToolService = nexus.service('nexusMcpMalformedTool', {
  list_tools: nexus.operation<null, unknown>(),
});

/** A hand-written list_tools operation that returns a tool with a numeric description. */
export const malformedToolHandler = nexus.serviceHandler(malformedToolService, {
  list_tools: async () => ({ tools: [{ name: 'bad', description: 42, inputSchema: { type: 'object' } }] }),
});

// Must match CHANGING_TOOLS_SERVICE in workflows/nexus-mcp.ts.
const changingToolsService = nexus.service('nexusMcpChangingTools', {
  list_tools: nexus.operation<null, unknown>(),
});

let changingToolsListings = 0;

/** A hand-written list_tools operation that returns a tool with a new name on each call. */
export const changingToolsHandler = nexus.serviceHandler(changingToolsService, {
  list_tools: async () => ({
    tools: [{ name: `tool_${++changingToolsListings}`, inputSchema: { type: 'object', properties: {} } }],
  }),
});
