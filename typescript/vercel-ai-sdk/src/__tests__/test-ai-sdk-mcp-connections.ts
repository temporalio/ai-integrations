import { randomUUID } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { AISDKError } from '@ai-sdk/provider';
import { jsonSchema } from 'ai';
import { createMCPClient, type MCPClient } from '@ai-sdk/mcp';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import {
  CallToolRequestSchema,
  InitializeRequestSchema,
  ListToolsRequestSchema,
  McpError,
} from '@modelcontextprotocol/sdk/types.js';
import test from 'ava';
import { ApplicationFailure, defaultFailureConverter, defaultPayloadConverter } from '@temporalio/common';
import { assertEventually } from '@temporalio/test-helpers';
import { createActivities, type McpClientFactory } from '..';
import { helloWorkflowGenerator, TestProvider } from './stubs/ai-sdk';

for (const idleMs of [0, 60_000]) {
  for (const operation of ['listTools', 'callTool']) {
    test(`${operation} rejects invalid MCP clients without retries (idle timeout ${idleMs})`, async (t) => {
      let closeCalls = 0;
      const close = async () => {
        closeCalls++;
      };
      // A connected MCP SDK Client, which a factory can return in place of the AI SDK one.
      const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
      // eslint-disable-next-line @typescript-eslint/no-deprecated
      const server = new Server({ name: 'test-server', version: '1.0.0' }, { capabilities: {} });
      let serverClosed = false;
      server.onclose = () => {
        serverClosed = true;
      };
      await server.connect(serverTransport);
      const sdkClient = new Client({ name: 'test-client', version: '1.0.0' });
      await sdkClient.connect(clientTransport);

      const invalidClients: [unknown, string][] = [
        [undefined, 'undefined'],
        [null, 'null'],
        [42, 'number'],
        [{}, 'Object'],
        [{ tools: async () => ({}) }, 'Object'],
        [{ close }, 'Object'],
        [{ tools: 1, close }, 'Object'],
        [{ tools: async () => ({}), close: 1 }, 'Object'],
        // A failing close() must not replace the validation failure.
        [
          {
            close: async () => {
              closeCalls++;
              throw new Error('close failed');
            },
          },
          'Object',
        ],
        [
          {
            close: () => {
              closeCalls++;
              throw new Error('close failed');
            },
          },
          'Object',
        ],
        [sdkClient, 'Client'],
      ];
      let client: unknown;
      let factoryCalls = 0;
      const name = `invalid-${operation}-${idleMs}`;
      const provider = new TestProvider(helloWorkflowGenerator());
      const activities = createActivities(
        provider,
        {
          [name]: async () => {
            factoryCalls++;
            return client as MCPClient;
          },
        },
        { mcpConnectionIdleTimeout: idleMs }
      ) as Record<string, (args: unknown) => Promise<unknown>>;

      for (const [value, kind] of invalidClients) {
        // Passed in place of the factory, the value fails when the Worker is built.
        t.throws(() => createActivities(provider, { [name]: value as McpClientFactory }), {
          instanceOf: TypeError,
          message: `MCP client factory '${name}' is ${kind}, not a function.`,
        });

        client = value;
        const err = await t.throwsAsync(
          activities[`${name}-${operation}`]!({ name: 'testTool', input: {}, options: {} }),
          { instanceOf: ApplicationFailure }
        );
        t.true(err!.nonRetryable);
        t.is(err!.type, 'MCPClientFactoryTypeError');
        t.is(
          err!.message,
          `MCP client factory '${name}' returned ${kind}, not a client with tools() and close() methods.`
        );
      }
      t.is(factoryCalls, invalidClients.length);
      // Rejected clients with a callable close() are closed once each.
      t.is(closeCalls, 4);
      t.true(serverClosed);
    });

    test(`${operation} preserves MCP factory failures (idle timeout ${idleMs})`, async (t) => {
      const failure = new Error('connection refused');
      let factoryCalls = 0;
      const name = `failed-${operation}-${idleMs}`;
      const activities = createActivities(
        new TestProvider(helloWorkflowGenerator()),
        {
          [name]: async () => {
            factoryCalls++;
            throw failure;
          },
        },
        { mcpConnectionIdleTimeout: idleMs }
      ) as Record<string, (args: unknown) => Promise<unknown>>;

      for (let attempt = 0; attempt < 2; attempt++) {
        const err = await t.throwsAsync(activities[`${name}-${operation}`]!({}));
        t.is(err, failure);
      }
      t.is(factoryCalls, 2);
    });
  }
}

test('callToolActivity awaits tool.execute before closing MCP client', async (t) => {
  // Track the order of operations to verify close() is called AFTER execute() completes
  const operationOrder: string[] = [];

  // Create a mock MCP client that tracks when close() is called
  // We only need to implement the methods used by callToolActivity: tools() and close()
  const mockMcpClient = {
    async tools() {
      return {
        testTool: {
          description: 'A test tool',
          inputSchema: { type: 'object' },
          execute: async (_input: unknown, _options: unknown) => {
            operationOrder.push('execute-start');
            // Simulate async work - without await in the activity, close() will be called before this resolves
            await new Promise((resolve) => setTimeout(resolve, 50));
            operationOrder.push('execute-end');
            return { result: 'success' };
          },
        },
      };
    },
    async close() {
      operationOrder.push('close');
    },
  };

  // Create a factory that returns the mock client - cast to any since we only implement the methods we need

  const mockMcpClientFactory = async () => mockMcpClient as any;

  // Create activities with the mock MCP client factory. mcpConnectionIdleTimeout: 0 opts out of
  // connection reuse so this test's create-then-close-per-call assertion still holds.
  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { testServer: mockMcpClientFactory },
    { mcpConnectionIdleTimeout: 0 }
  ) as Record<string, (args: unknown) => Promise<unknown>>;

  // Get the callTool activity
  const callToolActivity = activities['testServer-callTool']!;
  t.truthy(callToolActivity, 'callToolActivity should exist');

  // Call the activity
  const result = await callToolActivity({
    name: 'testTool',
    input: {},
    options: {},
  });

  // Verify the result
  t.deepEqual(result, { result: 'success' });

  // Verify the order: execute should complete BEFORE close is called
  t.deepEqual(
    operationOrder,
    ['execute-start', 'execute-end', 'close'],
    'close() should be called after execute() completes, not before'
  );
});

test('MCP client connection is reused across repeated tools()/callTool invocations within the idle window', async (t) => {
  let factoryCalls = 0;
  const closeCalls: string[] = [];

  const mockMcpClientFactory = async () => {
    factoryCalls++;
    const clientId = `client-${factoryCalls}`;
    return {
      async tools() {
        return {
          testTool: {
            description: 'A test tool',
            // The real @ai-sdk/mcp client always normalizes tool input schemas into a Schema
            // object via `jsonSchema()` before returning them from `tools()`; a bare JSON
            // Schema literal (e.g. `{ type: 'object' }`) is not a valid `FlexibleSchema` and
            // makes `asSchema()` in `extractTools` (used by `listToolsActivity`) throw.
            inputSchema: jsonSchema({ type: 'object' }),
            execute: async () => ({ result: clientId }),
          },
        };
      },
      async close() {
        closeCalls.push(clientId);
      },
    } as any;
  };

  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { reuseServer: mockMcpClientFactory },
    { mcpConnectionIdleTimeout: '1 minute' }
  ) as Record<string, (args: unknown) => Promise<unknown>>;

  const listToolsActivity = activities['reuseServer-listTools']!;
  const callToolActivity = activities['reuseServer-callTool']!;

  await listToolsActivity({});
  const firstResult = await callToolActivity({ name: 'testTool', input: {}, options: {} });
  const secondResult = await callToolActivity({ name: 'testTool', input: {}, options: {} });

  t.is(factoryCalls, 1, 'mcpClientFactory should only be called once while the connection is reused');
  t.deepEqual(firstResult, { result: 'client-1' });
  t.deepEqual(secondResult, { result: 'client-1' });
  t.deepEqual(closeCalls, [], 'the connection should not be closed while still within the idle window');
});

test('idle MCP client connection is closed and evicted after the idle timeout elapses', async (t) => {
  let factoryCalls = 0;
  const closeCalls: string[] = [];

  const mockMcpClientFactory = async () => {
    factoryCalls++;
    const clientId = `client-${factoryCalls}`;
    return {
      async tools() {
        return {
          testTool: {
            description: 'A test tool',
            inputSchema: { type: 'object' },
            execute: async () => ({ result: clientId }),
          },
        };
      },
      async close() {
        closeCalls.push(clientId);
      },
    } as any;
  };

  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { idleEvictServer: mockMcpClientFactory },
    { mcpConnectionIdleTimeout: 20 }
  ) as Record<string, (args: unknown) => Promise<unknown>>;

  const callToolActivity = activities['idleEvictServer-callTool']!;

  await callToolActivity({ name: 'testTool', input: {}, options: {} });
  t.is(factoryCalls, 1);
  t.deepEqual(closeCalls, [], 'connection should still be open immediately after the call');

  // Timer callbacks can be delayed on busy runners; wait for eviction instead of a fixed sleep.
  await assertEventually(t, (t) => {
    t.deepEqual(closeCalls, ['client-1'], 'connection should be closed once the idle timeout elapses');
  });

  // A subsequent call should reconnect via a fresh factory call.
  await callToolActivity({ name: 'testTool', input: {}, options: {} });
  t.is(factoryCalls, 2, 'a new connection should be created after eviction');
});

test('a long-running call is not evicted mid-call by a short idle timeout', async (t) => {
  let factoryCalls = 0;
  const closeCalls: string[] = [];

  const mockMcpClientFactory = async () => {
    factoryCalls++;
    const clientId = `client-${factoryCalls}`;
    return {
      async tools() {
        return {
          testTool: {
            description: 'A test tool',
            inputSchema: { type: 'object' },
            execute: async () => {
              // Run well past the configured idle timeout while the call is in flight.
              await new Promise((resolve) => setTimeout(resolve, 100));
              return { result: clientId };
            },
          },
        };
      },
      async close() {
        closeCalls.push(clientId);
      },
    } as any;
  };

  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { longCallServer: mockMcpClientFactory },
    { mcpConnectionIdleTimeout: 20 }
  ) as Record<string, (args: unknown) => Promise<unknown>>;

  const callToolActivity = activities['longCallServer-callTool']!;

  const result = await callToolActivity({ name: 'testTool', input: {}, options: {} });

  t.deepEqual(result, { result: 'client-1' });
  t.deepEqual(closeCalls, [], 'the connection must not be closed by the idle timer while the call is still in flight');
  t.is(factoryCalls, 1, 'the in-flight call should not have triggered a reconnect');
});

test('a tool-level error on one concurrent call does not evict the connection out from under a sibling call', async (t) => {
  let factoryCalls = 0;
  const closeCalls: string[] = [];
  let markHealthyCallStarted!: () => void;
  const healthyCallStarted = new Promise<void>((resolve) => {
    markHealthyCallStarted = resolve;
  });
  let releaseHealthyCall!: () => void;
  const healthyCallCanFinish = new Promise<void>((resolve) => {
    releaseHealthyCall = resolve;
  });

  const mockMcpClientFactory = async () => {
    factoryCalls++;
    const clientId = `client-${factoryCalls}`;
    return {
      async tools() {
        return {
          failingTool: {
            description: 'A tool that always fails',
            inputSchema: { type: 'object' },
            execute: async () => {
              await healthyCallStarted;
              throw new Error('business logic failure, unrelated to the connection');
            },
          },
          slowTool: {
            description: 'A slow but healthy tool',
            inputSchema: { type: 'object' },
            execute: async () => {
              markHealthyCallStarted();
              await healthyCallCanFinish;
              return { result: clientId };
            },
          },
        };
      },
      async close() {
        closeCalls.push(clientId);
      },
    } as any;
  };

  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { sharedServer: mockMcpClientFactory },
    { mcpConnectionIdleTimeout: '1 minute' }
  ) as Record<string, (args: unknown) => Promise<unknown>>;

  const callToolActivity = activities['sharedServer-callTool']!;

  const failingCall = callToolActivity({ name: 'failingTool', input: {}, options: {} });
  const healthyCall = callToolActivity({ name: 'slowTool', input: {}, options: {} });

  await t.throwsAsync(failingCall, { message: /business logic failure/ });
  const closeCallsWhileSiblingInFlight = [...closeCalls];
  releaseHealthyCall();

  const healthyResult = await healthyCall;
  t.deepEqual(
    closeCallsWhileSiblingInFlight,
    [],
    'the shared connection must not be closed while the sibling call is still in flight'
  );
  t.deepEqual(healthyResult, { result: 'client-1' }, 'the sibling call should complete successfully');
  t.is(factoryCalls, 1, 'both concurrent calls should have shared the same pooled connection');
});

test('mcpConnectionIdleTimeout: 0 opts out of connection reuse (create-then-close every call)', async (t) => {
  let factoryCalls = 0;
  const closeCalls: string[] = [];

  const mockMcpClientFactory = async () => {
    factoryCalls++;
    const clientId = `client-${factoryCalls}`;
    return {
      async tools() {
        return {
          testTool: {
            description: 'A test tool',
            inputSchema: { type: 'object' },
            execute: async () => ({ result: clientId }),
          },
        };
      },
      async close() {
        closeCalls.push(clientId);
      },
    } as any;
  };

  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { optOutServer: mockMcpClientFactory },
    { mcpConnectionIdleTimeout: 0 }
  ) as Record<string, (args: unknown) => Promise<unknown>>;

  const callToolActivity = activities['optOutServer-callTool']!;

  await callToolActivity({ name: 'testTool', input: {}, options: {} });
  await callToolActivity({ name: 'testTool', input: {}, options: {} });

  t.is(factoryCalls, 2, 'a fresh client should be created for every call when reuse is disabled');
  t.deepEqual(closeCalls, ['client-1', 'client-2'], 'each client should be closed immediately after its call');
});

for (const idleMs of [0, 60_000]) {
  for (const operation of ['listTools', 'callTool']) {
    test(`${operation} fails non-retryably on unfixable JSON-RPC errors (idle timeout ${idleMs})`, async (t) => {
      let rpcCode = 0;
      const fail = async () => {
        throw new McpError(rpcCode, `rpc error ${rpcCode}`);
      };
      const name = `protocol-${operation}-${idleMs}`;
      const activities = createActivities(
        new TestProvider(helloWorkflowGenerator()),
        {
          [name]: async () => {
            // eslint-disable-next-line @typescript-eslint/no-deprecated
            const server = new Server({ name: 'test-server', version: '1.0.0' }, { capabilities: { tools: {} } });
            server.setRequestHandler(ListToolsRequestSchema, async () => {
              if (operation === 'listTools') return fail();
              return { tools: [{ name: 'testTool', inputSchema: { type: 'object' as const } }] };
            });
            server.setRequestHandler(CallToolRequestSchema, fail);
            const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
            await server.connect(serverTransport);
            return createMCPClient({ transport: clientTransport });
          },
        },
        { mcpConnectionIdleTimeout: idleMs }
      ) as Record<string, (args: unknown) => Promise<unknown>>;
      const run = () => activities[`${name}-${operation}`]!({ name: 'testTool', input: {}, options: {} });

      // Parse error, invalid request, method not found and invalid params.
      for (const code of [-32700, -32600, -32601, -32602]) {
        rpcCode = code;
        const error = await t.throwsAsync(run(), { instanceOf: ApplicationFailure });
        t.true(error!.nonRetryable, `code ${code} is non-retryable`);
        t.is(error!.type, 'MCPProtocolError');
        t.is(error!.message, `MCP error ${code}: rpc error ${code}`);
      }

      // An internal error may succeed on retry.
      rpcCode = -32603;
      const error = await t.throwsAsync(run());
      t.false(error instanceof ApplicationFailure && error.nonRetryable);
    });
  }
}

/** A real AI SDK client connected to an in-memory MCP server. */
async function inMemoryClient(
  // eslint-disable-next-line @typescript-eslint/no-deprecated
  setup: (server: Server) => void,
  options: { maxRetries?: number; failFirstCall?: boolean } = {}
): Promise<MCPClient> {
  // eslint-disable-next-line @typescript-eslint/no-deprecated
  const server = new Server({ name: 'test-server', version: '1.0.0' }, { capabilities: { tools: {} } });
  setup(server);
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  await server.connect(serverTransport);
  if (options.failFirstCall) {
    const send = clientTransport.send.bind(clientTransport);
    let failed = false;
    clientTransport.send = async (message, sendOptions) => {
      if (!failed && 'method' in message && message.method === 'tools/call') {
        failed = true;
        throw Object.assign(new Error('service unavailable'), { statusCode: 503 });
      }
      await send(message, sendOptions);
    };
  }
  return createMCPClient({ transport: clientTransport, maxRetries: options.maxRetries });
}

function mcpActivities(name: string, factory: McpClientFactory, idleMs: number) {
  const activities = createActivities(
    new TestProvider(helloWorkflowGenerator()),
    { [name]: factory },
    { mcpConnectionIdleTimeout: idleMs }
  ) as Record<string, (args: unknown) => Promise<unknown>>;
  return (operation: string) => activities[`${name}-${operation}`]!({ name: 'testTool', input: {}, options: {} });
}

// eslint-disable-next-line @typescript-eslint/no-deprecated
const listTestTool = (server: Server) =>
  server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [{ name: 'testTool', inputSchema: { type: 'object' as const } }],
  }));

test('MCP protocol failures do not record the error data of the server', async (t) => {
  const run = mcpActivities(
    'protocol-data',
    () =>
      inMemoryClient((server) => {
        listTestTool(server);
        server.setRequestHandler(CallToolRequestSchema, async () => {
          throw new McpError(-32602, 'bad arguments', { token: 'secret-from-server' });
        });
      }),
    0
  );
  const error = await t.throwsAsync(run('callTool'), { instanceOf: ApplicationFailure });
  t.deepEqual(error!.details, [-32602]);
  const failure = defaultFailureConverter.errorToFailure(error!, defaultPayloadConverter);
  t.false(JSON.stringify(failure).includes('secret-from-server'));
});

for (const idleMs of [0, 60_000]) {
  test(`a JSON-RPC error on initialize fails non-retryably (idle timeout ${idleMs})`, async (t) => {
    const run = mcpActivities(
      `protocol-initialize-${idleMs}`,
      () =>
        inMemoryClient((server) => {
          server.setRequestHandler(InitializeRequestSchema, async () => {
            throw new McpError(-32602, 'unsupported protocol version');
          });
        }),
      idleMs
    );
    for (const operation of ['listTools', 'callTool']) {
      const error = await t.throwsAsync(run(operation), { instanceOf: ApplicationFailure });
      t.true(error!.nonRetryable);
      t.is(error!.type, 'MCPProtocolError');
    }
  });

  test(`a factory connection error is passed on unchanged (idle timeout ${idleMs})`, async (t) => {
    const connectionError = new Error('connection refused');
    const run = mcpActivities(
      `factory-error-${idleMs}`,
      async () => {
        throw connectionError;
      },
      idleMs
    );
    t.is(await t.throwsAsync(run('listTools')), connectionError);
  });
}

test('a JSON-RPC error after a client retry fails non-retryably', async (t) => {
  const run = mcpActivities(
    'protocol-retried',
    () =>
      inMemoryClient(
        (server) => {
          listTestTool(server);
          server.setRequestHandler(CallToolRequestSchema, async () => {
            throw new McpError(-32602, 'bad arguments');
          });
        },
        { maxRetries: 1, failFirstCall: true }
      ),
    0
  );
  const error = await t.throwsAsync(run('callTool'), { instanceOf: ApplicationFailure });
  t.true(error!.nonRetryable);
  t.is(error!.type, 'MCPProtocolError');
  t.is(error!.message, 'MCP error -32602: bad arguments');
});

/** An MCP server over HTTP that can lose its sessions, as a server that restarts does. */
async function sessionServer() {
  const sessions = new Map<string, StreamableHTTPServerTransport>();
  const http = createServer((req, res) => {
    void (async () => {
      // This server offers no stream for messages that it starts itself.
      if (req.method === 'GET') return void res.writeHead(405).end();
      const sessionId = req.headers['mcp-session-id'] as string | undefined;
      let transport = sessionId === undefined ? undefined : sessions.get(sessionId);
      if (sessionId !== undefined && transport === undefined) {
        // MCP lets the server leave out the `id` of an error response.
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ jsonrpc: '2.0', error: { code: -32600, message: 'Session not found' } }));
        return;
      }
      if (transport === undefined) {
        const created = new StreamableHTTPServerTransport({
          sessionIdGenerator: randomUUID,
          onsessioninitialized: (id) => void sessions.set(id, created),
        });
        transport = created;
        // eslint-disable-next-line @typescript-eslint/no-deprecated
        const server = new Server({ name: 'test-server', version: '1.0.0' }, { capabilities: { tools: {} } });
        listTestTool(server);
        server.setRequestHandler(CallToolRequestSchema, async () => ({ content: [{ type: 'text', text: 'ok' }] }));
        await server.connect(transport);
      }
      await transport.handleRequest(req, res);
    })();
  });
  await new Promise<void>((resolve) => http.listen(0, '127.0.0.1', resolve));
  return {
    url: `http://127.0.0.1:${(http.address() as AddressInfo).port}/mcp`,
    loseSessions: () => sessions.clear(),
    close: () => {
      http.closeAllConnections();
      http.close();
    },
  };
}

for (const operation of ['listTools', 'callTool']) {
  test(`${operation} stays retryable when the server lost the session of a reused connection`, async (t) => {
    const server = await sessionServer();
    t.teardown(server.close);
    let factoryCalls = 0;
    const run = mcpActivities(
      `lost-session-${operation}`,
      () => {
        factoryCalls++;
        return createMCPClient({ transport: { type: 'http', url: server.url } });
      },
      60_000
    );
    await run(operation);
    server.loseSessions();

    const error = await t.throwsAsync(run(operation), { message: 'Session not found' });
    t.false(error instanceof ApplicationFailure, 'the error is passed on unchanged, so it is retried');
    t.is(factoryCalls, 1, 'the failed call used the pooled connection');

    await t.notThrowsAsync(run(operation), 'the next attempt opens a new session');
    t.is(factoryCalls, 2);
  });
}

for (const [reason, fields, retryable] of [
  ['session not found', { code: -32600, message: 'Session not found' }, true],
  ['session terminated', { code: -32600, message: 'Session terminated' }, true],
  ['HTTP 404 with another message', { code: -32600, message: 'Unknown session', statusCode: 404 }, true],
  ['HTTP 400', { code: -32600, message: 'Invalid request', statusCode: 400 }, false],
  ['error data', { code: -32600, message: 'Session not found', data: { id: 's1' } }, false],
  ['HTTP 404 with another code', { code: -32601, message: 'Method not found', statusCode: 404 }, false],
] as const) {
  test(`only a lost session keeps an invalid request retryable: ${reason}`, async (t) => {
    // The fields that `@ai-sdk/mcp` sets; only its newer versions set `statusCode`.
    const mcpError = Object.assign(new AISDKError({ name: 'MCPClientError', message: fields.message }), fields);
    const run = mcpActivities(
      `lost-session-match-${reason}`,
      async () => {
        throw mcpError;
      },
      0
    );
    const error = await t.throwsAsync(run('listTools'));
    if (retryable) {
      t.is(error, mcpError);
    } else {
      t.true(error instanceof ApplicationFailure && error.nonRetryable);
    }
  });
}
