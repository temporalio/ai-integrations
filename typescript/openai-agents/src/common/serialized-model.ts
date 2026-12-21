import type {
  ModelSettings,
  SerializedHandoff,
  SerializedOutputType,
  SerializedTool,
  StreamEvent,
} from '@openai/agents-core';

export type JsonValue = null | string | number | boolean | JsonValue[] | { [k: string]: JsonValue };

// JSON-safe projection of upstream `ModelRequest`. `signal` (AbortSignal) is
// intentionally excluded — Temporal cancellation supplies the equivalent.
export interface SerializedModelRequest {
  systemInstructions?: string;
  input: JsonValue;
  modelSettings: ModelSettings;
  tools: SerializedTool[];
  toolsExplicitlyProvided?: boolean;
  outputType: SerializedOutputType;
  handoffs: SerializedHandoff[];
  prompt?: JsonValue;
  previousResponseId?: string;
  conversationId?: string;
  tracing: JsonValue;
  overridePromptModel?: boolean;
  /** Upstream's internal `reasoningEffortImplicit` marker, which models use to drop an implicit effort. */
  reasoningEffortImplicit?: boolean;
  /**
   * No model was named and the agent set no model settings, so `modelSettings` holds only the run's.
   * The Worker adds upstream's defaults for its own default model, as upstream does when it resolves
   * the model in the same process.
   */
  implicitModelSettings?: boolean;
  /**
   * With `implicitModelSettings`, the run settings set to `undefined`, which clear a default: a key,
   * or a key of `reasoning` or `text` such as `reasoning.effort`.
   */
  clearedModelSettings?: string[];
}

export interface SerializedModelResponse {
  usage: JsonValue;
  output: JsonValue[];
  responseId?: string;
  providerData?: Record<string, JsonValue>;
}

export interface InvokeModelActivityInput {
  modelName: string;
  request: SerializedModelRequest;
  /** Activities scheduled by 2.0 keep their original input without this flag, including on retries. */
  propagateCancellation?: boolean;
}

export type SerializedStreamEvent = JsonValue;

// StreamEvents are JSON-by-construction (zod-inferred), so the cast is a no-op at
// runtime. Centralize it here so the boundary assumption is documented, not scattered.
export function toSerializedStreamEvent(event: StreamEvent): SerializedStreamEvent {
  return event as unknown as SerializedStreamEvent;
}

export function fromSerializedStreamEvent(event: SerializedStreamEvent): StreamEvent {
  return event as unknown as StreamEvent;
}

export interface InvokeModelStreamActivityInput extends InvokeModelActivityInput {
  streamingTopic: string;
  /** Stream publisher batch flush interval, as a Duration string. */
  streamingBatchInterval?: string;
}
