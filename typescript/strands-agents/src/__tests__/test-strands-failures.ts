import { once } from 'node:events';
import { createServer } from 'node:http2';
import type { AddressInfo } from 'node:net';
import type { Message, ModelStreamEvent, StreamOptions } from '@strands-agents/sdk';
import { BedrockModel, ContextWindowOverflowError, ModelError, ModelThrottledError } from '@strands-agents/sdk';
import type { TestFn } from 'ava';
import { WorkflowFailedError, WorkflowUpdateFailedError } from '@temporalio/client';
import { ActivityFailure, ApplicationFailure } from '@temporalio/common';
import { SimplePlugin } from '@temporalio/plugin';
import { temporal } from '@temporalio/proto';
import type { BaseContext } from '@temporalio/test-helpers';
import { test as anyTest, createBaseBundlerOptions, helpers } from '@temporalio/test-helpers';
import { StrandsPlugin } from '..';
import { classifyProviderError } from '../provider-errors';
import { setupTestEnv, StubModel, textTurn } from './helpers/strands';
import {
  doneSignal,
  helloAgent,
  statefulAgent,
  streamingAgent,
  turnsAgent,
  turnUpdate,
  updateTurnsAgent,
} from './workflows/strands';

const test = anyTest as TestFn<BaseContext>;

setupTestEnv(test);

/** A stub model whose context holds `limit` messages: a longer request overflows, as a provider's would. */
class SmallContextModel extends StubModel {
  constructor(
    private readonly limit: number,
    turns: ModelStreamEvent[][]
  ) {
    super(turns);
  }

  override async *stream(messages: Message[], options?: StreamOptions): AsyncIterable<ModelStreamEvent> {
    if (messages.length > this.limit) {
      throw new ContextWindowOverflowError(`${messages.length} messages do not fit`);
    }
    yield* super.stream(messages, options);
  }
}

/** Convenience: a reply cut off at the model's token limit, so Strands throws `MaxTokensError`. */
function maxTokensTurn(text: string): ModelStreamEvent[] {
  return [...textTurn(text).slice(0, -1), { type: 'modelMessageStopEvent', stopReason: 'maxTokens' }];
}

const BENIGN = temporal.api.enums.v1.ApplicationErrorCategory.APPLICATION_ERROR_CATEGORY_BENIGN;

test('a context overflow in the model activity lets the agent trim the conversation', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  // Also with a caller's converter that decodes the overflow to a `TemporalFailure` that is not an
  // `ApplicationFailure`. The worker bundles the workflows itself so the bundle uses that converter.
  const otherFailureClass = {
    workflowBundle: undefined,
    workflowsPath: require.resolve('./workflows/strands'),
    bundlerOptions: createBaseBundlerOptions(),
    dataConverter: { failureConverterPath: require.resolve('./domain-failure-converter') },
  };
  for (const options of [{}, otherFailureClass]) {
    // Three turns fill the six messages the model holds; the fourth overflows until the agent trims.
    const model = new SmallContextModel(6, ['one', 'two', 'three', 'four'].map(textTurn));
    const worker = await createWorker({ ...options, plugins: [new StrandsPlugin({ models: { test: () => model } })] });
    const history = await worker.runUntil(async () => {
      const handle = await startWorkflow(turnsAgent, {
        args: [['1', '2', '3', '4']],
        workflowExecutionTimeout: '30 seconds',
      });
      t.deepEqual(await handle.result(), ['four', 6]);
      return handle.fetchHistory();
    });
    // The overflow failed the model activity once, as a benign failure.
    const failures = (history.events ?? []).flatMap((e) => {
      const info = e.activityTaskFailedEventAttributes?.failure?.applicationFailureInfo;
      return info ? [[info.type, info.category]] : [];
    });
    t.deepEqual(failures, [['ContextWindowOverflowError', BENIGN]]);
  }
});

test('a context overflow the agent cannot trim fails the run as non-retryable', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  // The model holds no message, so the overflow survives every trim.
  const worker = await createWorker({
    plugins: [new StrandsPlugin({ models: { test: () => new SmallContextModel(0, []) } })],
  });
  await worker.runUntil(async () => {
    const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '30 seconds' });
    const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
    t.deepEqual(err?.cause instanceof ApplicationFailure && [err.cause.type, err.cause.nonRetryable], [
      'ContextWindowOverflowError',
      true,
    ]);
    // The model activity's failure stays in the cause chain.
    const causes: Error[] = [];
    for (let cause: unknown = err?.cause; cause instanceof Error; cause = cause.cause) causes.push(cause);
    t.true(causes.some((cause) => cause instanceof ActivityFailure));
  });
});

test('a Strands terminal error thrown in workflow code fails the run as non-retryable', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  const worker = await createWorker({
    plugins: [new StrandsPlugin({ models: { test: () => new StubModel([maxTokensTurn('cut off')]) } })],
  });
  await worker.runUntil(async () => {
    // Before, the workflow task failed on every attempt until this timeout.
    const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '30 seconds' });
    const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
    t.deepEqual(err?.cause instanceof ApplicationFailure && [err.cause.type, err.cause.nonRetryable], [
      'MaxTokensError',
      true,
    ]);
  });
});

test('a Strands terminal error in an update handler fails the update', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  const worker = await createWorker({
    plugins: [new StrandsPlugin({ models: { test: () => new StubModel([maxTokensTurn('cut off')]) } })],
  });
  await worker.runUntil(async () => {
    const handle = await startWorkflow(updateTurnsAgent, { workflowExecutionTimeout: '30 seconds' });
    const err = await t.throwsAsync(handle.executeUpdate(turnUpdate, { args: ['hello'] }), {
      instanceOf: WorkflowUpdateFailedError,
    });
    t.deepEqual(err?.cause instanceof ApplicationFailure && [err.cause.type, err.cause.nonRetryable], [
      'MaxTokensError',
      true,
    ]);
    // The run itself goes on.
    await handle.signal(doneSignal);
    t.is(await handle.result(), 'finished');
  });
});

test('a model activity that fails for good fails the run', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  class RejectingModel extends StubModel {
    // eslint-disable-next-line require-yield
    override async *stream(): AsyncIterable<ModelStreamEvent> {
      throw ApplicationFailure.nonRetryable('the provider rejected the request', 'ProviderError');
    }
  }
  const worker = await createWorker({
    plugins: [new StrandsPlugin({ models: { test: () => new RejectingModel([]) } })],
  });
  await worker.runUntil(async () => {
    // Before, the workflow task failed on every attempt and the run stayed open.
    const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '30 seconds' });
    const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
    t.true(err?.cause instanceof ActivityFailure);
    t.deepEqual(err?.cause?.cause instanceof ApplicationFailure && err.cause.cause.type, 'ProviderError');
  });
});

/** A stub model that throws `error` on its first `failures` calls, as a provider client would. */
class FailingModel extends StubModel {
  calls = 0;
  constructor(
    private readonly error: () => Error,
    private readonly failures: number,
    turns: ModelStreamEvent[][]
  ) {
    super(turns);
  }

  override async *stream(messages: Message[], options?: StreamOptions): AsyncIterable<ModelStreamEvent> {
    this.calls++;
    if (this.calls <= this.failures) throw this.error();
    yield* super.stream(messages, options);
  }
}

/** An error shaped like an AWS SDK v3 service exception, which Strands' `BedrockModel` re-throws as it is. */
function awsError(name: string, status: number): Error {
  return Object.assign(new Error(`${name} from the provider`), {
    name,
    $fault: 'client',
    $metadata: { httpStatusCode: status },
  });
}

for (const [label, error] of [
  ['a Bedrock 403', () => awsError('AccessDeniedException', 403)],
  ['an OpenAI-style 401', () => Object.assign(new Error('bad key'), { name: 'AuthenticationError', status: 401 })],
] as const) {
  test(`${label} from the model fails the run as non-retryable`, async (t) => {
    const { createWorker, startWorkflow } = helpers(t);
    const model = new FailingModel(error, Infinity, []);
    const worker = await createWorker({ plugins: [new StrandsPlugin({ models: { test: () => model } })] });
    await worker.runUntil(async () => {
      // Before, the activity was retried until the run timed out.
      const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '20 seconds' });
      const err = await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
      t.true(err?.cause instanceof ActivityFailure);
      const failure = err?.cause?.cause;
      t.true(failure instanceof ApplicationFailure);
      t.is((failure as ApplicationFailure).type, error().name);
      t.true((failure as ApplicationFailure).nonRetryable);
      t.is(model.calls, 1);
    });
  });
}

test('a retryable provider status from the model is retried', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  const model = new FailingModel(() => awsError('ServiceUnavailableException', 503), 1, [textTurn('hi')]);
  const worker = await createWorker({ plugins: [new StrandsPlugin({ models: { test: () => model } })] });
  await worker.runUntil(async () => {
    const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '30 seconds' });
    await handle.result();
    t.is(model.calls, 2);
  });
});

/** A {@link FailingModel} that keeps the conversation server-side, so it runs in the stateful activities. */
class StatefulFailingModel extends FailingModel {
  override get stateful(): boolean {
    return true;
  }
}

test('a permanent provider error is not retried on the streaming and stateful paths', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  const error = () => awsError('AccessDeniedException', 403);
  const model = new FailingModel(error, Infinity, []);
  const stateful = new StatefulFailingModel(error, Infinity, []);
  const worker = await createWorker({
    plugins: [new StrandsPlugin({ models: { test: () => model, stateful: () => stateful } })],
  });
  await worker.runUntil(async () => {
    const options = { workflowExecutionTimeout: '20 seconds' } as const;
    const handles = [
      await startWorkflow(streamingAgent, { args: ['hello'], ...options }),
      await startWorkflow(statefulAgent, { args: ['plain'], ...options }),
      await startWorkflow(statefulAgent, { args: ['streaming'], ...options }),
    ];
    for (const handle of handles) {
      // `statefulAgent` catches the failure, so read it from the history.
      await handle.result().catch(() => undefined);
      const { events } = await handle.fetchHistory();
      const failures = (events ?? []).flatMap((e) => {
        const info = e.activityTaskFailedEventAttributes?.failure?.applicationFailureInfo;
        return info ? [[info.type, info.nonRetryable]] : [];
      });
      t.deepEqual(failures, [['AccessDeniedException', true]]);
    }
    t.deepEqual([model.calls, stateful.calls], [1, 2]);
  });
});

test('an interceptor inside the plugin sees the provider error itself', async (t) => {
  const { createWorker, startWorkflow } = helpers(t);
  const error = awsError('AccessDeniedException', 403);
  const seen: unknown[] = [];
  const observer = new SimplePlugin({
    name: 'observer',
    workerInterceptors: (existing) => ({
      ...existing,
      activity: [
        ...(existing?.activity ?? []),
        () => ({
          inbound: {
            async execute(input, next) {
              try {
                return await next(input);
              } catch (err) {
                seen.push(err);
                throw err;
              }
            },
          },
        }),
      ],
    }),
  });
  const models = { test: () => new FailingModel(() => error, Infinity, []) };
  const worker = await createWorker({ plugins: [new StrandsPlugin({ models }), observer] });
  await worker.runUntil(async () => {
    const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '20 seconds' });
    await t.throwsAsync(handle.result(), { instanceOf: WorkflowFailedError });
  });
  t.is(seen.length, 1);
  t.is(seen[0], error);
});

for (const [code, status, body] of [
  ['RequestTimeout', 400, {}],
  ['ModelErrorException', 424, { originalStatusCode: 503 }],
  ['InvalidSignatureException', 403, { message: 'Signature expired: 1 is now earlier than 2' }],
] as const) {
  test(`a Bedrock ${status} ${code} is retried`, async (t) => {
    const { createWorker, startWorkflow } = helpers(t);
    // Answers the first Converse call with the error and the next one with a reply.
    let calls = 0;
    const server = createServer((req, res) => {
      req.resume();
      const failed = ++calls === 1;
      res.writeHead(failed ? status : 200, {
        'content-type': 'application/json',
        ...(failed ? { 'x-amzn-errortype': code } : {}),
      });
      const reply = {
        output: { message: { role: 'assistant', content: [{ text: 'hi' }] } },
        stopReason: 'end_turn',
        usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
        metrics: { latencyMs: 1 },
      };
      res.end(JSON.stringify(failed ? { message: code, ...body } : reply));
    }).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const model = new BedrockModel({
      modelId: 'test',
      region: 'us-east-1',
      stream: false,
      clientConfig: {
        endpoint: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
        credentials: { accessKeyId: 'test', secretAccessKey: 'test' },
        maxAttempts: 1,
      },
    });
    try {
      const worker = await createWorker({ plugins: [new StrandsPlugin({ models: { test: () => model } })] });
      await worker.runUntil(async () => {
        const handle = await startWorkflow(helloAgent, { args: ['hello'], workflowExecutionTimeout: '30 seconds' });
        await t.notThrowsAsync(handle.result());
      });
      t.is(calls, 2);
    } finally {
      server.close();
    }
  });
}

test('the provider error classification honors each SDK retry signal', (t) => {
  const aws = (name: string, status: number, extra: object = {}) => Object.assign(awsError(name, status), extra);
  const http = (status: number | undefined, shouldRetry?: string) =>
    Object.assign(new Error('http'), {
      status,
      headers: new Headers(shouldRetry === undefined ? {} : { 'x-should-retry': shouldRetry }),
    });
  const vercel = (statusCode: number | undefined, isRetryable: boolean) =>
    new ModelError('vercel', { cause: Object.assign(new Error('api call'), { statusCode, isRetryable }) });

  const permanent = [
    aws('ValidationException', 400),
    aws('InvalidSignatureException', 403),
    aws('ModelErrorException', 424, { originalStatusCode: 400 }),
    http(404),
    http(429, 'false'),
    http(503, 'false'),
    http(401, 'unknown'),
    vercel(401, false),
    vercel(200, false),
    vercel(undefined, false),
  ];
  for (const err of permanent) {
    const failure = classifyProviderError(err);
    t.true(failure instanceof ApplicationFailure && failure.nonRetryable && failure.type === err.name, String(err));
  }

  const retryable = [
    aws('Throttling', 400),
    aws('SomeException', 400, { $retryable: {} }),
    aws('RequestTimeTooSkewed', 403, { $metadata: { httpStatusCode: 403, clockSkewCorrected: true } }),
    aws('InvalidSignatureException', 403, { message: 'Signature expired: 1 is now earlier than 2' }),
    aws('ModelErrorException', 424),
    aws('ModelErrorException', 424, { originalStatusCode: 429 }),
    aws('InternalServerException', 500),
    http(400, 'true'),
    http(409),
    http(undefined),
    vercel(400, true),
    vercel(503, true),
    vercel(undefined, true),
    new ModelError('no cause'),
    new ModelThrottledError('throttled', { cause: aws('ValidationException', 400) }),
    ApplicationFailure.retryable('mine'),
    undefined,
    null,
  ];
  for (const err of retryable) t.is(classifyProviderError(err), err, String(err));
});
