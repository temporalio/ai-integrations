// Test workflow using AI model
// `ai` is deliberately imported before the workflow entry point: the bundle for these tests is
// built through AiSdkPlugin, whose `configureBundler` prepends the polyfill installer to the
// webpack entry, so import order must not matter.
import {
  embedMany,
  generateText,
  isStepCount,
  Output,
  streamText,
  tool,
  wrapLanguageModel,
} from 'ai';
import type { LanguageModelMiddleware } from 'ai';
import type { LanguageModelV4StreamPart } from '@ai-sdk/provider';
import { OpenTelemetry } from '@ai-sdk/otel';
import { z } from 'zod/v3';
import {
  CancellationScope,
  condition,
  createEventGroup,
  defineSignal,
  proxyActivities,
  setHandler,
  sleep,
  type EventGroupMarker,
} from '@temporalio/workflow';
import { WorkflowStream } from '@temporalio/workflow-streams/workflow';
import {
  TemporalEmbeddingModel,
  TemporalLanguageModel,
  TemporalMCPClient,
  TemporalProvider,
  temporalProvider,
} from '../../workflow';
import { NexusMCPServer, type NexusMCPServerOptions } from '../../nexus-mcp';
import { findPayloadChange, type PayloadChange } from '../helpers/payload-round-trip';
import type * as activities from '../activities/ai-sdk';

const { downloadNotes, getWeather } = proxyActivities<typeof activities>({
  startToCloseTimeout: '1 minute',
});

export async function helloWorldAgent(prompt: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt,
    instructions: 'You only respond in haikus.',
  });
  return result.text;
}

export async function toolsWorkflow(question: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt: question,
    instructions: 'You are a helpful agent.',
    tools: {
      getWeather: tool({
        description: 'Get the weather for a given city',
        inputSchema: z.object({
          location: z.string().describe('The location to get the weather for'),
        }),
        execute: async (input, _options) => getWeather(input),
      }),
    },
    stopWhen: isStepCount(5),
  });
  return result.text;
}

const transparentPng =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';

export async function imageToolWorkflow(): Promise<string> {
  if (btoa(atob(transparentPng)) !== transparentPng) {
    throw new Error('Base64 polyfill round trip failed');
  }

  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt: 'Call the screenshot tool, then describe the image.',
    tools: {
      screenshot: tool({
        description: 'Take a screenshot',
        inputSchema: z.object({}),
        execute: async () => ({ data: transparentPng, mimeType: 'image/png' }),
        toModelOutput: ({ output }) => ({
          type: 'content',
          value: [
            {
              type: 'file',
              data: { type: 'data', data: output.data },
              mediaType: output.mimeType,
            },
          ],
        }),
      }),
    },
    stopWhen: isStepCount(3),
  });
  return result.text;
}

export async function binaryFileWorkflow(bytes: number[]): Promise<number[]> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Edit this file.' },
          {
            type: 'file',
            data: { type: 'data', data: new Uint8Array(bytes) },
            mediaType: 'application/octet-stream',
          },
        ],
      },
    ],
  });
  return Array.from(result.files[0]!.uint8Array);
}

export async function fileUrlWorkflow(baseUrl: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Describe the image and the notes.' },
          { type: 'image', image: new URL(`${baseUrl}/image`) },
          { type: 'file', data: new URL(`${baseUrl}/notes`), mediaType: 'text/plain' },
        ],
      },
    ],
  });
  return result.text;
}

export async function mediaTypeUrlWorkflow(baseUrl: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Describe the image.' },
          {
            type: 'file',
            data: new URL(`${baseUrl}/image`),
            mediaType: 'application/octet-stream',
          },
        ],
      },
    ],
  });
  return result.text;
}

// Downloads through an Activity of its own, which worked before the model Activity did it.
export async function experimentalDownloadWorkflow(baseUrl: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Describe the notes.' },
          { type: 'file', data: new URL(`${baseUrl}/notes`), mediaType: 'text/plain' },
        ],
      },
    ],
    experimental_download: async (requests) =>
      await Promise.all(
        requests.map(async ({ url, isUrlSupportedByModel }) => {
          if (isUrlSupportedByModel) return null;
          const text = await downloadNotes(url.toString());
          const data = Uint8Array.from(text, (char) => char.charCodeAt(0));
          return { data, mediaType: 'text/plain' };
        })
      ),
  });
  return result.text;
}

export async function generateObjectWorkflow(): Promise<string> {
  const { output } = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    output: Output.object({
      schema: z.object({
        recipe: z.object({
          name: z.string(),
          ingredients: z.array(z.object({ name: z.string(), amount: z.string() })),
          steps: z.array(z.string()),
        }),
      }),
    }),
    prompt: 'Generate a lasagna recipe.',
  });
  return output.recipe.name;
}

export async function middlewareWorkflow(prompt: string): Promise<string> {
  const cache = new Map<string, any>();
  const middleware: LanguageModelMiddleware = {
    specificationVersion: 'v4',
    wrapGenerate: async ({ doGenerate, params }) => {
      const cacheKey = JSON.stringify(params);
      if (cache.has(cacheKey)) {
        return cache.get(cacheKey);
      }

      const result = await doGenerate();

      cache.set(cacheKey, result);

      return result;
    },
  };

  const model = wrapLanguageModel({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    middleware,
  });

  const result = await generateText({
    model,
    prompt,
    instructions: 'You only respond in haikus.',
  });
  return result.text;
}

export async function telemetryWorkflow(prompt: string): Promise<string> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt,
    instructions: 'You only respond in haikus.',
    telemetry: {
      isEnabled: true,
      integrations: new OpenTelemetry(),
    },
  });
  return result.text;
}

export async function mcpWorkflow(prompt: string): Promise<string> {
  const mcpClient = new TemporalMCPClient({ name: 'testServer' });
  const tools = await mcpClient.tools();
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt,
    tools,
    instructions: 'What files do you have?',
    stopWhen: isStepCount(5),
  });
  return result.text;
}

/**
 * Test workflow that returns MCP tool schema structure for assertion.
 * Used to verify inputSchema survives activity serialization correctly.
 */
export async function mcpSchemaTestWorkflow(): Promise<{
  toolName: string;
  schemaType: string | undefined;
  hasProperties: boolean;
  propertyDescription: string | undefined;
}> {
  const mcpClient = new TemporalMCPClient({ name: 'testServer' });
  const tools = await mcpClient.tools();

  const [toolName, tool] = Object.entries(tools)[0]!;

  const schema = (tool as any).inputSchema.jsonSchema;

  return {
    toolName,
    schemaType: schema.type,
    hasProperties: schema.properties !== undefined,
    propertyDescription: schema.properties?.testParam?.description,
  };
}

/**
 * Workflow that demonstrates embedding model support.
 * Uses the temporalProvider to generate embeddings for multiple text values.
 */
export async function embeddingWorkflow(
  values: string[]
): Promise<{ count: number; dimensions: number; totalTokens?: number }> {
  const result = await embedMany({
    model: temporalProvider.embeddingModel('text-embedding-3-small'),
    values,
  });

  return {
    count: result.embeddings.length,
    dimensions: result.embeddings[0]?.length ?? 0,
    totalTokens: result.usage?.tokens,
  };
}

export async function chunkedEmbeddingWorkflow(
  values: string[],
  maxEmbeddingsPerCall?: number
): Promise<number[][]> {
  const provider = new TemporalProvider({ embeddingModel: { maxEmbeddingsPerCall } });
  const result = await embedMany({ model: provider.embeddingModel('echo'), values });
  return result.embeddings;
}

export async function streamingMetadataWorkflow(): Promise<LanguageModelV4StreamPart[]> {
  new WorkflowStream();
  const model = new TemporalLanguageModel('streaming-test-model', {
    streamingTopic: 'ai-sdk-test-stream',
    streamingBatchInterval: '1 millisecond',
  });
  const result = await model.doStream({
    prompt: [{ role: 'user', content: [{ type: 'text', text: 'test' }] }],
  });
  const parts: LanguageModelV4StreamPart[] = [];
  const reader = result.stream.getReader();

  while (true) {
    const { done, value } = await reader.read();
    if (done) return parts;
    parts.push(value);
  }
}

// Starts a timer when a reasoning part carries provider metadata, so the commands of
// the run depend on that metadata.
export async function reasoningMetadataTimerWorkflow(): Promise<boolean> {
  const parts = await streamingMetadataWorkflow();
  const hasMetadata = parts.some(
    (part) =>
      (part.type === 'reasoning-start' || part.type === 'reasoning-delta' || part.type === 'reasoning-end') &&
      part.providerMetadata !== undefined
  );
  if (hasMetadata) await sleep('1 millisecond');
  return hasMetadata;
}

// Starts a timer when a text part carries citations, so the commands of the run depend
// on them.
export async function citationsTimerWorkflow(): Promise<boolean> {
  const parts = await streamingMetadataWorkflow();
  const hasCitations = parts.some((part) => part.type === 'text-end' && part.citations !== undefined);
  if (hasCitations) await sleep('1 millisecond');
  return hasCitations;
}

export async function streamingToolsWorkflow(): Promise<number> {
  new WorkflowStream();
  const result = streamText({
    model: new TemporalLanguageModel('streaming-test-model', { streamingTopic: 'ai-sdk-test-stream' }),
    prompt: 'What is the weather in Tokyo?',
    tools: {
      getWeather: tool({
        description: 'Get the weather for a given city',
        inputSchema: z.object({ location: z.string() }),
        execute: async (input) => getWeather(input),
      }),
    },
    stopWhen: isStepCount(2),
  });
  return (await result.steps).length;
}

export async function slowModelWorkflow(
  call: 'stream' | 'generate' | 'embed',
  heartbeatTimeout?: number
): Promise<number> {
  new WorkflowStream();
  const activityOptions = { heartbeatTimeout, retry: { maximumAttempts: 1 } } as const;
  if (call === 'embed') {
    const model = new TemporalEmbeddingModel('slow-model', activityOptions);
    const result = await model.doEmbed({ values: ['test'] });
    return result.embeddings.length;
  }
  const model = new TemporalLanguageModel('slow-model', {
    ...activityOptions,
    streamingTopic: 'ai-sdk-test-stream',
    streamingBatchInterval: '1 millisecond',
  });
  const prompt = [{ role: 'user' as const, content: [{ type: 'text' as const, text: 'test' }] }];
  if (call === 'generate') {
    const result = await model.doGenerate({ prompt });
    return result.content.length;
  }
  const result = await model.doStream({ prompt });
  const reader = result.stream.getReader();
  let count = 0;
  while (!(await reader.read()).done) count++;
  return count;
}

export const abortRequest = defineSignal('abortRequest');

function describeError(err: unknown): string {
  return `${(err as Error).name}|${err instanceof Error}`;
}

// A short heartbeat timeout lets the Activity learn about cancellation quickly.
const abortTestProvider = new TemporalProvider({
  languageModel: { heartbeatTimeout: '2 seconds' },
  embeddingModel: { heartbeatTimeout: '2 seconds' },
});

export async function abortableGenerateWorkflow(abortFirst: boolean): Promise<string> {
  const controller = new AbortController();
  if (abortFirst) controller.abort();
  setHandler(abortRequest, () => controller.abort());
  try {
    const result = await generateText({
      model: abortTestProvider.languageModel('gpt-4o-mini'),
      prompt: 'hi',
      abortSignal: controller.signal,
    });
    return `text:${result.text}`;
  } catch (err) {
    return `error:${describeError(err)}`;
  }
}

export async function abortableEmbedWorkflow(): Promise<number> {
  const result = await embedMany({
    model: abortTestProvider.embeddingModel('text-embedding-3-small'),
    values: ['a', 'b'],
    abortSignal: new AbortController().signal,
  });
  return result.embeddings.length;
}

// A model call next to a plain Activity. Each branch schedules one more Activity when its
// first one completes, so the order of those two commands shows which branch ran first.
export async function modelNextToPlainActivityWorkflow(activityTaskQueue: string): Promise<void> {
  const plain = proxyActivities<typeof activities>({
    startToCloseTimeout: '1 minute',
    taskQueue: activityTaskQueue,
  });
  const model = new TemporalEmbeddingModel('text-embedding-3-small', {
    taskQueue: activityTaskQueue,
  });
  const afterModel = async (): Promise<void> => {
    await model.doEmbed({ values: ['a'] });
    await plain.getWeather({ location: 'after the model call' });
  };
  const afterPlain = async (): Promise<void> => {
    await Promise.all([plain.getWeather({ location: 'plain' })]);
    await plain.downloadNotes('after the plain Activity');
  };
  await Promise.all([afterModel(), afterPlain()]);
}

export async function abortDuringEmbedWorkflow(): Promise<string> {
  const controller = new AbortController();
  setHandler(abortRequest, () => controller.abort());
  try {
    const result = await embedMany({
      model: abortTestProvider.embeddingModel('text-embedding-3-small'),
      values: ['a', 'b'],
      abortSignal: controller.signal,
    });
    return `count:${result.embeddings.length}`;
  } catch (err) {
    return `error:${describeError(err)}`;
  }
}

export async function abortableStreamWorkflow(): Promise<string[]> {
  new WorkflowStream();
  const controller = new AbortController();
  setHandler(abortRequest, () => controller.abort());
  const result = streamText({
    model: new TemporalLanguageModel('streaming-test-model', {
      streamingTopic: 'ai-sdk-abort-stream',
      heartbeatTimeout: '2 seconds',
    }),
    prompt: 'hi',
    abortSignal: controller.signal,
  });
  const types: string[] = [];
  for await (const part of result.stream) types.push(part.type);
  return types;
}

export interface Forecast {
  city: string;
  forecast: string;
}

export const releaseForecast = defineSignal('releaseForecast');

/** Backs the asynchronous Nexus MCP tool. With `wait`, it runs until it gets `releaseForecast`. */
export async function forecastBackingWorkflow(input: { city: string; wait?: boolean }): Promise<Forecast> {
  let released = !input.wait;
  setHandler(releaseForecast, () => {
    released = true;
  });
  await condition(() => released);
  return { city: input.city, forecast: 'snow' };
}

/** Lists the Nexus MCP tools and lets the model call them. */
export async function nexusMcpAgentWorkflow(
  server: NexusMCPServerOptions,
  prompt: string
): Promise<{ toolNames: string[]; toolOutputs: unknown[]; toolOutputChanges: PayloadChange[]; text: string }> {
  const tools = await new NexusMCPServer(server).tools();
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt,
    tools,
    stopWhen: isStepCount(5),
  });
  const toolOutputs = result.steps.flatMap((step) => step.toolResults.map((toolResult) => toolResult.output));
  return {
    toolNames: Object.keys(tools).sort(),
    toolOutputs,
    // Checked here, before the Workflow result passes through the payload converter. The model
    // Activity gets each output in the next step's prompt.
    toolOutputChanges: toolOutputs.flatMap((output) => findPayloadChange(output) ?? []),
    text: result.text,
  };
}

/**
 * Runs generateText with its default single step while a tool call runs. The test cancels the
 * Workflow during the call.
 */
export async function nexusMcpGenerateTextCancelWorkflow(
  server: NexusMCPServerOptions
): Promise<{ toolErrors: string[]; consideredCancelled: boolean }> {
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt: 'Forecast for Oslo?',
    tools: await new NexusMCPServer(server).tools(),
  });
  return {
    toolErrors: result.content.flatMap((part) => (part.type === 'tool-error' ? [String(part.error)] : [])),
    consideredCancelled: CancellationScope.current().consideredCancelled,
  };
}

/** Runs streamText with its default single step while a tool call runs, like the generateText workflow. */
export async function nexusMcpStreamTextCancelWorkflow(
  server: NexusMCPServerOptions
): Promise<{ toolErrors: string[]; consideredCancelled: boolean }> {
  new WorkflowStream();
  const result = streamText({
    model: new TemporalLanguageModel('streaming-test-model', { streamingTopic: 'ai-sdk-nexus-mcp-stream' }),
    prompt: 'Forecast for Oslo?',
    tools: await new NexusMCPServer(server).tools(),
  });
  const toolErrors: string[] = [];
  for await (const part of result.stream) {
    if (part.type === 'tool-error') toolErrors.push(String(part.error));
  }
  return { toolErrors, consideredCancelled: CancellationScope.current().consideredCancelled };
}

/** Returns the description and JSON schema of each Nexus MCP tool. */
export async function nexusMcpToolSchemasWorkflow(
  server: NexusMCPServerOptions
): Promise<Record<string, { description: string | undefined; jsonSchema: unknown; type: string | undefined }>> {
  const tools = await new NexusMCPServer(server).tools();
  return Object.fromEntries(
    Object.entries(tools).map(([name, tool]) => [
      name,
      { description: tool.description as string | undefined, jsonSchema: (tool.inputSchema as any).jsonSchema, type: tool.type },
    ])
  );
}

/** Calls one Nexus MCP tool directly and returns its output. */
export async function nexusMcpCallWorkflow(
  server: NexusMCPServerOptions,
  toolName: string,
  input: Record<string, unknown>
): Promise<unknown> {
  const tools = await new NexusMCPServer(server).tools();
  return await tools[toolName]!.execute!(input, { toolCallId: 'call-1', messages: [] } as any);
}

/** Builds the server from a class instance whose service and endpoint are getters. */
export async function nexusMcpGetterOptionsWorkflow(server: NexusMCPServerOptions): Promise<string[]> {
  class GetterOptions {
    get service(): string {
      return server.service;
    }
    get endpoint(): string {
      return server.endpoint;
    }
  }
  return Object.keys(await new NexusMCPServer(new GetterOptions()).tools()).sort();
}

/** Calls one Nexus MCP tool with an `abortSignal` that the `abortRequest` signal aborts. */
export async function nexusMcpAbortWorkflow(
  server: NexusMCPServerOptions,
  toolName: string,
  input: Record<string, unknown>
): Promise<string> {
  const controller = new AbortController();
  setHandler(abortRequest, () => controller.abort());
  const tools = await new NexusMCPServer(server).tools();
  try {
    await tools[toolName]!.execute!(input, {
      toolCallId: 'call-1',
      messages: [],
      abortSignal: controller.signal,
    } as any);
    return 'completed';
  } catch (err) {
    return (err as Error).name;
  }
}

/**
 * Constructs a server with an event group, then adds an entry that is not a marker to the caller's
 * list. The server keeps its own copy, so list_tools schedules with the marker only.
 */
export async function nexusMcpEventGroupsWorkflow(server: NexusMCPServerOptions): Promise<string[]> {
  const eventGroups: EventGroupMarker[] = [createEventGroup('weather tools')];
  const nexusServer = new NexusMCPServer({ ...server, nexusOperationOptions: { eventGroups } });
  eventGroups.push('not a marker' as unknown as EventGroupMarker);
  return Object.keys(await nexusServer.tools()).sort();
}

/** Lets the model call the ImageTools screenshot tool. Returns the tool's model output and metadata. */
export async function nexusMcpImageWorkflow(
  server: NexusMCPServerOptions
): Promise<{ modelOutputs: unknown[]; title: unknown; metadata: unknown }> {
  const tools = await new NexusMCPServer({ ...server, service: 'ImageTools' }).tools();
  const result = await generateText({
    model: temporalProvider.languageModel('gpt-4o-mini'),
    prompt: 'Take a screenshot.',
    tools,
    stopWhen: isStepCount(2),
  });
  return {
    // The tool messages hold the output that the next model call gets.
    modelOutputs: result.steps.flatMap((step) =>
      step.response.messages.flatMap((message) =>
        message.role === 'tool' ? message.content.map((part) => ('output' in part ? part.output : undefined)) : []
      )
    ),
    title: (tools.screenshot as { title?: unknown }).title,
    metadata: (tools.screenshot as { metadata?: unknown }).metadata,
  };
}

/** Constructs a server with an event group lookalike that is not from createEventGroup(). */
export async function nexusMcpLookalikeMarkerWorkflow(server: NexusMCPServerOptions): Promise<void> {
  const lookalike = { withScope: async <T>(fn: () => Promise<T>) => await fn() };
  new NexusMCPServer({ ...server, nexusOperationOptions: { eventGroups: [lookalike] } });
}
