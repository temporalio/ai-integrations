/**
 * Unit tests for how the per-server MCP activities evict their pooled connection after a failed call
 * and when the last Worker stops.
 *
 * Runs the real `{server}-callTool` / `{server}-listTools` activities in a MockActivityEnvironment against a
 * fake `McpClient`, or Strands' own against an in-process HTTP server, so no Temporal server or workflow is needed.
 */
import { randomUUID } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'ava';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { CallToolRequestSchema, McpError } from '@modelcontextprotocol/sdk/types.js';
import { McpClient } from '@strands-agents/sdk';
import { ApplicationFailure } from '@temporalio/common';
import { MockActivityEnvironment } from '@temporalio/testing';
import { StrandsPlugin } from '..';
import { buildCallToolActivity, buildListToolsActivity, McpConnections } from '../temporal-mcp-client';
import type { CallToolInput } from '../temporal-mcp-client';

/**
 * Fake MCP client factory. Every client it creates has an id (`client-1`, `client-2`, ...) and records
 * `disconnect()` calls in `disconnects`. Like the real MCP SDK, `disconnect()` rejects calls still in flight on
 * that client, so closing a connection under an active call surfaces as "Connection closed".
 */
function fakeMcpClients(behavior: {
  callTool: (clientId: string, toolName: string) => Promise<unknown>;
  listTools?: (clientId: string) => Promise<unknown[]>;
  ping?: () => Promise<unknown>;
}) {
  const state = { factoryCalls: 0, disconnects: [] as string[] };
  const factory = (): McpClient => {
    const id = `client-${++state.factoryCalls}`;
    let closed = false;
    let rejectInflight: (err: Error) => void = () => {};
    const closedPromise = new Promise<never>((_, reject) => {
      rejectInflight = reject;
    });
    closedPromise.catch(() => {});
    return {
      async connect() {},
      async disconnect() {
        closed = true;
        state.disconnects.push(id);
        rejectInflight(new Error('Connection closed'));
      },
      async callTool(tool: { name: string }) {
        if (closed) throw new Error('Connection closed');
        return Promise.race([behavior.callTool(id, tool.name), closedPromise]);
      },
      async listTools() {
        if (closed) throw new Error('Connection closed');
        return Promise.race([behavior.listTools?.(id) ?? Promise.resolve([]), closedPromise]);
      },
      client: { ping: behavior.ping ?? (async () => ({})) },
    } as unknown as McpClient;
  };
  return { factory, state };
}

function deferred<T = void>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

/** Let fire-and-forget disconnects scheduled by `McpConnections.release` run. */
const flush = () => new Promise<void>((resolve) => setImmediate(resolve));

const input = (toolName: string): CallToolInput => ({ toolName, args: {} });

for (const operation of ['listTools', 'callTool']) {
  test(`${operation} rejects invalid MCP factory results before connecting`, async (t) => {
    const calls: string[] = [];
    const methods = ['connect', 'disconnect', 'listTools', 'callTool'] as const;
    const client = Object.fromEntries(methods.map((method) => [method, async () => calls.push(method)]));
    const invalidResults: [unknown, string][] = [
      [undefined, 'undefined'],
      [null, 'null'],
      [{}, 'Object'],
      ...methods.map((method): [unknown, string] => [{ ...client, [method]: undefined }, 'Object']),
      ...methods.map((method): [unknown, string] => [{ ...client, [method]: 1 }, 'Object']),
      // The MCP SDK's Client, which has close() in place of disconnect().
      [new Client({ name: 'test-client', version: '1.0.0' }), 'Client'],
    ];
    let result: unknown;
    let factoryCalls = 0;
    const factory = (): McpClient => {
      factoryCalls++;
      return result as McpClient;
    };
    const connections = new McpConnections();
    const activity: (args: CallToolInput & { server: string }) => Promise<unknown> = operation === 'listTools'
      ? buildListToolsActivity('invalid', factory, connections)
      : buildCallToolActivity('invalid', factory, connections);
    for (const [value, kind] of invalidResults) {
      // Passed in place of the factory, the value fails when the Worker is built.
      t.throws(() => new StrandsPlugin({ mcpClients: { invalid: value as () => McpClient } }), {
        instanceOf: TypeError,
        message: `MCP client factory 'invalid' is ${kind}, not a function.`,
      });

      result = value;
      const err = await t.throwsAsync(new MockActivityEnvironment().run(activity, { ...input('echo'), server: 'invalid' }), {
        instanceOf: ApplicationFailure,
      });
      t.true(err!.nonRetryable);
      t.is(err!.type, 'MCPClientFactoryTypeError');
      t.is(
        err!.message,
        `MCP client factory 'invalid' returned ${kind}, not a client with connect(), disconnect(), listTools() and callTool() methods.`
      );
    }
    t.is(factoryCalls, invalidResults.length);
    t.deepEqual(calls, []);
  });

  test(`${operation} preserves an MCP factory exception`, async (t) => {
    const failure = new Error('factory failed');
    let factoryCalls = 0;
    const factory = (): McpClient => {
      factoryCalls++;
      throw failure;
    };
    const connections = new McpConnections();
    const activity: (args: CallToolInput & { server: string }) => Promise<unknown> = operation === 'listTools'
      ? buildListToolsActivity('failure', factory, connections)
      : buildCallToolActivity('failure', factory, connections);
    for (let attempt = 0; attempt < 2; attempt++) {
      t.is(await t.throwsAsync(new MockActivityEnvironment().run(activity, { ...input('echo'), server: 'failure' })), failure);
    }
    t.is(factoryCalls, 2);
  });
}

test('a failed callTool does not close the shared connection under an in-flight sibling call', async (t) => {
  const server = 'siblingServer';
  const slowStarted = deferred();
  const releaseSlow = deferred();
  const { factory, state } = fakeMcpClients({
    callTool: async (clientId, toolName) => {
      if (toolName === 'slow') {
        slowStarted.resolve();
        await releaseSlow.promise;
        return { handledBy: clientId };
      }
      if (toolName === 'fail') {
        await slowStarted.promise;
        throw new Error('tool failed');
      }
      return { handledBy: clientId };
    },
  });
  const connections = new McpConnections();
  const callTool = buildCallToolActivity(server, factory, connections);

  const slowCall = new MockActivityEnvironment().run(callTool, input('slow'));
  const failingCall = new MockActivityEnvironment().run(callTool, input('fail'));

  await t.throwsAsync(failingCall, { message: 'tool failed' });
  await flush();
  t.deepEqual(state.disconnects, [], 'the connection must stay open while the slow call is in flight');
  t.is(state.factoryCalls, 1, 'both concurrent calls should have shared one connection');

  // The failed connection is not reused: a call made after the failure opens a fresh one.
  t.deepEqual(await new MockActivityEnvironment().run(callTool, input('ok')), { handledBy: 'client-2' });
  t.is(state.factoryCalls, 2);
  t.deepEqual(state.disconnects, [], 'the broken connection must stay open until the slow call drains');

  releaseSlow.resolve();
  t.deepEqual(await slowCall, { handledBy: 'client-1' }, 'the slow call must still succeed');
  await flush();
  t.deepEqual(state.disconnects, ['client-1'], 'the broken connection is closed once its last call finishes');

  await connections.evict(server);
  t.deepEqual(state.disconnects, ['client-1', 'client-2']);
});

test('a failed listTools does not close the shared connection under an in-flight callTool', async (t) => {
  const server = 'listFailServer';
  const slowStarted = deferred();
  const releaseSlow = deferred();
  const { factory, state } = fakeMcpClients({
    callTool: async (clientId) => {
      slowStarted.resolve();
      await releaseSlow.promise;
      return { handledBy: clientId };
    },
    listTools: async () => {
      await slowStarted.promise;
      throw new Error('list failed');
    },
  });
  const connections = new McpConnections();
  const callTool = buildCallToolActivity(server, factory, connections);
  const listTools = buildListToolsActivity(server, factory, connections);

  const slowCall = new MockActivityEnvironment().run(callTool, input('slow'));
  await t.throwsAsync(new MockActivityEnvironment().run(listTools, { server }), { message: 'list failed' });
  await flush();
  t.deepEqual(state.disconnects, [], 'the connection must stay open while the callTool is in flight');

  releaseSlow.resolve();
  t.deepEqual(await slowCall, { handledBy: 'client-1' });
  await flush();
  t.deepEqual(state.disconnects, ['client-1']);
  t.is(state.factoryCalls, 1);
});

// JSON-RPC error *responses*. The transport delivered them, so the connection is fine.
// -32601 is what a mistyped tool name comes back as; -32602 is invalid params.
const APPLICATION_ERROR_CODES = [-32700, -32600, -32601, -32602, -32603, -32042] as const;
// Same codes the Python MCP pool refuses to reuse: connection closed, request
// timeout, unsupported protocol version.
const UNUSABLE_CONNECTION_CODES = [-32000, -32001, -32022] as const;

function clientsThatFailOnce(code: number) {
  let failed = false;
  return fakeMcpClients({
    callTool: async (clientId, toolName) => {
      if (toolName === 'fail' && !failed) {
        failed = true;
        throw new McpError(code, 'tool rejected');
      }
      return { handledBy: clientId };
    },
    listTools: async () => {
      if (!failed) {
        failed = true;
        throw new McpError(code, 'list rejected');
      }
      return [];
    },
  });
}

for (const operation of ['listTools', 'callTool'] as const) {
  test(`a JSON-RPC error from ${operation} keeps the shared connection`, async (t) => {
    for (const code of APPLICATION_ERROR_CODES) {
      const server = `keep-${operation}-${code}`;
      const { factory, state } = clientsThatFailOnce(code);
      const connections = new McpConnections();
      const activity = (
        operation === 'listTools'
          ? buildListToolsActivity(server, factory, connections)
          : buildCallToolActivity(server, factory, connections)
      ) as (args: CallToolInput | { server: string }) => Promise<unknown>;
      const failing = operation === 'listTools' ? { server } : input('fail');
      const err = await t.throwsAsync(new MockActivityEnvironment().run(activity, failing));
      t.true(err instanceof McpError, `${operation} ${code} did not surface the McpError`);
      t.is((err as McpError).code, code);
      await flush();
      t.deepEqual(state.disconnects, [], `${operation} code ${code} retired a connection that answered`);
      const again = operation === 'listTools' ? { server } : input('ok');
      await new MockActivityEnvironment().run(activity, again);
      t.is(state.factoryCalls, 1, `${operation} code ${code} opened a second connection`);
      await connections.evict(server);
    }
  });

  test(`an unusable McpError from ${operation} retires the shared connection`, async (t) => {
    for (const code of UNUSABLE_CONNECTION_CODES) {
      const server = `drop-${operation}-${code}`;
      const { factory, state } = clientsThatFailOnce(code);
      const connections = new McpConnections();
      const activity = (
        operation === 'listTools'
          ? buildListToolsActivity(server, factory, connections)
          : buildCallToolActivity(server, factory, connections)
      ) as (args: CallToolInput | { server: string }) => Promise<unknown>;
      const failing = operation === 'listTools' ? { server } : input('fail');
      const err = await t.throwsAsync(new MockActivityEnvironment().run(activity, failing));
      t.true(err instanceof McpError);
      await flush();
      t.deepEqual(state.disconnects, ['client-1'], `${operation} code ${code} left a dead connection cached`);
      const again = operation === 'listTools' ? { server } : input('ok');
      await new MockActivityEnvironment().run(activity, again);
      t.is(state.factoryCalls, 2, `${operation} code ${code} reused a dead connection`);
      await connections.evict(server);
    }
  });
}

/** A Streamable HTTP MCP server with sessions. `expireSessions` makes it answer 404 to every open one. */
async function startMcpHttpServer() {
  const sessions = new Map<string, StreamableHTTPServerTransport>();
  const state = { opened: 0 };
  const http = createServer((req, res) => {
    void (async () => {
      const id = req.headers['mcp-session-id'] as string | undefined;
      let transport = id === undefined ? undefined : sessions.get(id);
      if (id !== undefined && transport === undefined) {
        res.writeHead(404).end('Session not found');
        return;
      }
      if (transport === undefined) {
        const opened = new StreamableHTTPServerTransport({
          sessionIdGenerator: randomUUID,
          enableJsonResponse: true,
          onsessioninitialized: (sessionId) => {
            state.opened += 1;
            sessions.set(sessionId, opened);
          },
        });
        const { server } = new McpServer({ name: 'test-server', version: '1.0.0' }, { capabilities: { tools: {} } });
        server.setRequestHandler(CallToolRequestSchema, async ({ params }) => {
          // Worded like the SDK's wrapped transport errors, which the message alone can't tell apart.
          if (params.name === 'fail') throw new McpError(-32603, 'Error: Streamable HTTP error: tool failed');
          return { content: [{ type: 'text', text: 'ok' }] };
        });
        await server.connect(opened);
        transport = opened;
      }
      await transport.handleRequest(req, res);
    })();
  });
  await new Promise<void>((resolve) => http.listen(0, '127.0.0.1', resolve));
  return {
    state,
    url: `http://127.0.0.1:${(http.address() as AddressInfo).port}/mcp`,
    expireSessions: () => sessions.clear(),
    close: () => {
      http.closeAllConnections();
      http.close();
    },
  };
}

for (const [mode, config] of [
  ['direct', {}],
  ['task', { tasksConfig: {} }],
] as const) {
  test(`Strands' client in ${mode} mode reconnects after an expired session, not after an internal error`, async (t) => {
    const http = await startMcpHttpServer();
    t.teardown(http.close);
    const connections = new McpConnections();
    const activity = buildCallToolActivity('http', () => new McpClient({ url: http.url, ...config }), connections);
    const call = (toolName: string) => new MockActivityEnvironment().run(activity, input(toolName));

    await call('ok');
    const internal = await t.throwsAsync(call('fail'));
    t.is((internal as unknown as McpError).code, -32603);
    await call('ok');
    t.is(http.state.opened, 1, 'an internal error from the server retired a live session');

    http.expireSessions();
    await t.throwsAsync(call('ok'), { message: /Session not found/ });
    await call('ok');
    t.is(http.state.opened, 2, 'the expired session stayed cached');
    await connections.evict('http');
  });
}

test('an internal error from callTool keeps the connection only when it answers a ping', async (t) => {
  const outcomes: [string, () => Promise<unknown>, string[]][] = [
    ['answered', async () => ({}), []],
    ['refused', async () => Promise.reject(new McpError(-32601, 'Method not found')), []],
    ['timed out', async () => Promise.reject(new McpError(-32001, 'Request timed out')), ['client-1']],
    ['not sent', async () => Promise.reject(new Error('Not connected')), ['client-1']],
  ];
  for (const [outcome, ping, disconnects] of outcomes) {
    const { factory, state } = fakeMcpClients({
      callTool: async () => Promise.reject(new McpError(-32603, 'internal error')),
      ping,
    });
    const connections = new McpConnections();
    const activity = buildCallToolActivity('ping', factory, connections);
    await t.throwsAsync(new MockActivityEnvironment().run(activity, input('fail')), { message: /internal error/ });
    await flush();
    t.deepEqual(state.disconnects, disconnects, `ping ${outcome}`);
    await connections.evict('ping');
  }
});

test('a failed callTool with nothing else in flight closes the connection and the next call reconnects', async (t) => {
  const server = 'soloServer';
  const { factory, state } = fakeMcpClients({
    callTool: async (clientId, toolName) => {
      if (toolName === 'fail') throw new Error('tool failed');
      return { handledBy: clientId };
    },
  });
  const connections = new McpConnections();
  const callTool = buildCallToolActivity(server, factory, connections);

  await t.throwsAsync(new MockActivityEnvironment().run(callTool, input('fail')), { message: 'tool failed' });
  await flush();
  t.deepEqual(state.disconnects, ['client-1']);

  t.deepEqual(await new MockActivityEnvironment().run(callTool, input('ok')), { handledBy: 'client-2' });
  t.is(state.factoryCalls, 2);

  await connections.evict(server);
  t.deepEqual(state.disconnects, ['client-1', 'client-2']);
});

test('the last Worker to stop closes a connection only after its in-flight call finishes', async (t) => {
  const server = 'lastWorkerServer';
  const slowStarted = deferred();
  const releaseSlow = deferred();
  const { factory, state } = fakeMcpClients({
    callTool: async (clientId) => {
      slowStarted.resolve();
      await releaseSlow.promise;
      return { handledBy: clientId };
    },
  });
  const connections = new McpConnections();
  const callTool = buildCallToolActivity(server, factory, connections);
  const workerStopped = deferred();
  const worker = connections.use(() => workerStopped.promise);

  const slowCall = new MockActivityEnvironment().run(callTool, input('slow'));
  await slowStarted.promise;
  workerStopped.resolve();
  await worker;
  t.deepEqual(state.disconnects, [], 'the connection must stay open while its call is in flight');

  releaseSlow.resolve();
  t.deepEqual(await slowCall, { handledBy: 'client-1' });
  await flush();
  t.deepEqual(state.disconnects, ['client-1'], 'the connection is closed once its call finishes');
});
