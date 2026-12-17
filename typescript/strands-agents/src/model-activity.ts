import { Message, StateStore } from '@strands-agents/sdk';
import type { JSONValue, Model, ModelStreamEvent, StreamOptions } from '@strands-agents/sdk';
import { Context } from '@temporalio/activity';
import type { Info } from '@temporalio/activity';
import { ApplicationFailure, CancelledFailure, TemporalFailure } from '@temporalio/common';
import { WorkflowStreamClient } from '@temporalio/workflow-streams/client';
import type { Duration } from '@temporalio/common/lib/time';
import { autoHeartbeat } from './heartbeat';

/** Observes the model events produced during one Activity attempt. */
export interface StreamHandler {
  /** Fail the Activity on a handler error. Defaults to false, which logs the error. */
  raiseError?: boolean;
  /** Observe a model event as it arrives. The event also goes to Strands. */
  onEvent(event: Readonly<ModelStreamEvent>): void | Promise<void>;
  /** Flush or release resources when the attempt ends. */
  close?(): void | Promise<void>;
}

/** Worker-side context for one model Activity attempt. */
export interface StreamHandlerContext {
  readonly modelName: string;
  readonly activityInfo: Info;
  readonly cancellationSignal: AbortSignal;
}

/** Create a handler inside the Activity. Return undefined to skip this attempt. */
export type StreamHandlerFactory = (
  context: StreamHandlerContext
) => StreamHandler | undefined | Promise<StreamHandler | undefined>;

function streamHandlerFailure(error: unknown, context: Context, operation: string): Error {
  if (context.cancellationSignal.aborted) return context.cancellationSignal.reason;
  if (error instanceof TemporalFailure) return error;
  return ApplicationFailure.create({
    message: `Strands stream handler failed during ${operation}`,
    type: 'StrandsStreamHandlerError',
    cause: error instanceof Error ? error : ApplicationFailure.fromError(error),
  });
}

function shouldRaiseHandlerError(handler: StreamHandler, error: unknown, context: Context): boolean {
  return handler.raiseError === true || error instanceof CancelledFailure || context.cancellationSignal.aborted;
}

async function closeStreams(
  handlers: StreamHandler[],
  stream: WorkflowStreamClient | undefined,
  context: Context,
  failed: boolean
): Promise<void> {
  let failure: Error | undefined;
  for (const handler of handlers.reverse()) {
    try {
      await handler.close?.();
    } catch (error) {
      if (!failed && failure === undefined && shouldRaiseHandlerError(handler, error, context)) {
        failure = streamHandlerFailure(error, context, 'close');
      } else {
        context.log.warn('Strands stream handler close failed', { error });
      }
    }
  }

  try {
    await stream?.[Symbol.asyncDispose]();
  } catch (error) {
    if (!failed && failure === undefined) throw error;
    context.log.warn('Strands workflow stream close failed', { error });
  }
  if (failure !== undefined) throw failure;
}

/**
 * Reconstruct Strands `Message` instances from the wire data the workflow
 * payload converter delivered.
 *
 * Strands content-block and `Message` classes override `toJSON()` to project
 * themselves into Bedrock-style wire data (e.g. `TextBlock` → `{ text }`,
 * `ToolUseBlock` → `{ toolUse: {...} }`). Temporal's default payload
 * converter serializes activity input via `JSON.stringify`, which calls
 * those `toJSON`s, dropping the `type` discriminator and reshaping every
 * block. The receiving side sees plain Bedrock-shape objects that don't
 * match what `BedrockModel._formatContentBlock` (or any other Strands
 * `Model.stream` implementation) expects.
 *
 * `Message.fromMessageData` knows how to rebuild a `Message` and its blocks
 * from that wire shape via `contentBlockFromData`, so call it once on every
 * incoming message before handing them to the user-supplied `Model`.
 */
function rebuildMessages(messages: unknown): Message[] {
  if (!Array.isArray(messages)) {
    return [];
  }
  return messages.map((m) =>
    m instanceof Message ? m : Message.fromMessageData(m as Parameters<typeof Message.fromMessageData>[0])
  );
}

/**
 * Run `model.stream` with the activity's own cancellation signal as `cancelSignal`. Strands passes
 * the agent's `cancelSignal`, an `AbortSignal`, which reaches the activity as a plain object.
 *
 * Once the activity's cancellation reaches the worker, the signal is aborted. That stops the model
 * call only if the model passes `cancelSignal` to its client (Strands 1.19.0's `AnthropicModel`
 * does not); otherwise the call runs on and the activity can complete with its result. A remote
 * activity learns of cancellation only through heartbeats, so this needs a `heartbeatTimeout`,
 * which `TemporalModel` sets to 10 seconds unless the activity options set their own. Model
 * clients abort with their own errors (OpenAI's is named `Error`), which Temporal would record as a
 * failure, so after cancellation the activity throws the signal's `CancelledFailure` instead.
 */
async function* streamWithActivityCancellation(
  model: Model,
  messages: Message[],
  options?: StreamOptions
): AsyncGenerator<ModelStreamEvent> {
  const signal = Context.current().cancellationSignal;
  try {
    yield* model.stream(messages, { ...options, cancelSignal: signal });
  } catch (err) {
    if (signal.aborted) throw signal.reason;
    throw err;
  }
}

/**
 * Input for the `invokeModel` activity. Mirrors `Model.stream(messages, options)`
 * with the chosen factory name carried alongside.
 */
export interface InvokeModelInput {
  modelName?: string;
  messages: Message[];
  options?: StreamOptions;
}

/**
 * Input for the `invokeModelStreaming` activity. Adds the workflow-stream topic
 * to which each event is published, and the batch interval for publishes.
 */
export interface InvokeModelStreamingInput extends InvokeModelInput {
  streamingTopic: string;
  streamingBatchInterval: Duration;
}

/**
 * Input for the stateful model activities: a copy of the agent's model state, such as the last
 * response id, which the model reads and updates.
 */
export interface InvokeStatefulModelInput extends InvokeModelInput {
  modelState: Record<string, JSONValue>;
}

/** Input for the streaming stateful model activity. */
export interface InvokeStatefulModelStreamingInput extends InvokeModelStreamingInput {
  modelState: Record<string, JSONValue>;
}

/** A stateful model's events and its updated model state. */
export interface InvokeStatefulModelResult {
  events: ModelStreamEvent[];
  modelState: Record<string, JSONValue>;
}

/**
 * Input for the model config activity: the factory name, as in {@link InvokeModelInput}.
 */
export interface GetModelConfigInput {
  modelName?: string;
}

/**
 * The parts of the worker model that Strands reads in workflow code: the model id for traces, the
 * context window for proactive compression, and whether the model keeps the conversation
 * server-side. Nothing else is returned, so provider settings such as credentials never reach the
 * workflow history.
 */
export interface ModelConfigInfo {
  modelId?: string;
  contextWindowLimit?: number;
  stateful?: boolean;
}

/**
 * Holds the model factory map and exposes the model activities.
 *
 * Models are constructed lazily on first use and cached for the worker's
 * lifetime. `defaultName` is the implicit Bedrock fallback or the name of
 * the only configured factory.
 *
 * The model activities heartbeat at half the configured `heartbeatTimeout` via
 * {@link autoHeartbeat} so long model calls don't stall the worker's view
 * of activity liveness.
 */
export class ModelActivity {
  private readonly models: Map<string, Model> = new Map();

  constructor(
    private readonly factories: Record<string, () => Model>,
    private readonly defaultName?: string,
    private readonly streamHandlerFactories: readonly StreamHandlerFactory[] = []
  ) {
    this.invokeModel = autoHeartbeat(this.invokeModel.bind(this));
    this.invokeModelStreaming = autoHeartbeat(this.invokeModelStreaming.bind(this));
    this.invokeStatefulModel = autoHeartbeat(this.invokeStatefulModel.bind(this));
    this.invokeStatefulModelStreaming = autoHeartbeat(this.invokeStatefulModelStreaming.bind(this));
  }

  private resolveModelName(name?: string): string {
    const resolved = name ?? this.defaultName;
    if (resolved === undefined) {
      throw new Error(
        `TemporalAgent was constructed without an explicit \`model\`, but the plugin was configured ` +
          `with user-supplied \`models\`. Pass model='...' to TemporalAgent. ` +
          `Known: ${Object.keys(this.factories).sort().join(', ')}`
      );
    }
    return resolved;
  }

  private getModel(name: string): Model {
    let model = this.models.get(name);
    if (model === undefined) {
      const factory = this.factories[name];
      if (factory === undefined) {
        throw new Error(`Unknown model name '${name}'. Known: ${Object.keys(this.factories).sort().join(', ')}`);
      }
      model = factory();
      this.models.set(name, model);
    }
    return model;
  }

  async getModelConfig(input: GetModelConfigInput): Promise<ModelConfigInfo> {
    const model = this.getModel(this.resolveModelName(input.modelName));
    const { modelId, contextWindowLimit } = model.getConfig();
    return { modelId, contextWindowLimit, stateful: model.stateful };
  }

  async invokeModel(input: InvokeModelInput): Promise<ModelStreamEvent[]> {
    return this.runModel(input);
  }

  async invokeModelStreaming(input: InvokeModelStreamingInput): Promise<ModelStreamEvent[]> {
    return this.runModel(input, { streaming: input });
  }

  /**
   * The model for a stateless call. A stateful model cannot run here without the agent's model
   * state, and retrying does not bring it: the workflow chose this activity because its config
   * read had no stateful flag, from a worker without stateful support or from a model that became
   * stateful later, or because `TemporalModel` runs without `TemporalAgent` and never read the
   * config.
   */
  private getStatelessModel(name: string): Model {
    const model = this.getModel(name);
    if (model.stateful) {
      throw ApplicationFailure.create({
        type: 'StatefulModelOnStatelessPath',
        nonRetryable: true,
        message:
          `The worker model ${JSON.stringify(name)} is stateful, but the workflow ` +
          `called it without its model state. Its config was read from a worker without stateful ` +
          `support, the worker model became stateful after the run read its config, or ` +
          `TemporalModel runs without TemporalAgent and did not read it. Reset or terminate the run.`,
      });
    }
    return model;
  }

  /**
   * The model for a stateful call. A model that is no longer stateful ignores the model state, and
   * the agent, which read a stateful config, clears its messages after each turn, so the model
   * would see only each turn's new message: the worker model became stateless after the run read
   * its config.
   */
  private getStatefulModel(name: string): Model {
    const model = this.getModel(name);
    if (!model.stateful) {
      throw ApplicationFailure.create({
        type: 'StatelessModelOnStatefulPath',
        nonRetryable: true,
        message:
          `The worker model ${JSON.stringify(name)} is not stateful, but the run ` +
          `read a stateful config, so its agent does not keep the messages this model needs. The ` +
          `worker model became stateless after the run read its config. Reset or terminate the run.`,
      });
    }
    return model;
  }

  private async runModel(
    input: InvokeModelInput,
    { stateful, streaming }: { stateful?: boolean; streaming?: InvokeModelStreamingInput } = {}
  ): Promise<ModelStreamEvent[]> {
    const modelName = this.resolveModelName(input.modelName);
    const model = stateful ? this.getStatefulModel(modelName) : this.getStatelessModel(modelName);
    const messages = rebuildMessages(input.messages);
    const stream =
      streaming && WorkflowStreamClient.fromWithinActivity({ batchInterval: streaming.streamingBatchInterval });
    const context = Context.current();
    const handlerContext: StreamHandlerContext = {
      modelName,
      activityInfo: context.info,
      cancellationSignal: context.cancellationSignal,
    };
    const handlers: StreamHandler[] = [];
    const events: ModelStreamEvent[] = [];
    let failed = true;
    try {
      const topic = streaming && stream?.topic(streaming.streamingTopic);
      for (const factory of this.streamHandlerFactories) {
        try {
          const handler = await factory(handlerContext);
          if (handler !== undefined) handlers.push(handler);
        } catch (error) {
          throw streamHandlerFailure(error, context, 'setup');
        }
      }

      for await (const event of streamWithActivityCancellation(model, messages, input.options)) {
        events.push(event);
        topic?.publish(event);
        for (const handler of handlers) {
          try {
            await handler.onEvent(event);
          } catch (error) {
            if (shouldRaiseHandlerError(handler, error, context)) throw streamHandlerFailure(error, context, 'onEvent');
            context.log.warn('Strands stream handler onEvent failed', { error });
          }
        }
      }
      failed = false;
      return events;
    } finally {
      await closeStreams(handlers, stream, context, failed);
    }
  }

  // Stateful calls use their own activity types. A worker without stateful support does not
  // register them, so it cannot take such a call, drop the model state and return no updated state
  // while the agent clears its messages: the call fails there and is retried until a worker with
  // stateful support takes it.

  /** Run a stateful model with the agent's model state; return its events and the updated state. */
  async invokeStatefulModel(input: InvokeStatefulModelInput): Promise<InvokeStatefulModelResult> {
    const modelState = new StateStore(input.modelState);
    const events = await this.runModel({ ...input, options: { ...input.options, modelState } }, { stateful: true });
    return { events, modelState: modelState.getAll() };
  }

  /** As {@link invokeStatefulModel}, publishing each event as {@link invokeModelStreaming} does. */
  async invokeStatefulModelStreaming(input: InvokeStatefulModelStreamingInput): Promise<InvokeStatefulModelResult> {
    const modelState = new StateStore(input.modelState);
    const events = await this.runModel(
      { ...input, options: { ...input.options, modelState } },
      { stateful: true, streaming: input }
    );
    return { events, modelState: modelState.getAll() };
  }
}
