package io.temporal.langchain4j.activity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.internal.AsyncNotSupported;
import dev.langchain4j.mcp.client.DefaultMcpClient;
import dev.langchain4j.mcp.client.McpCallContext;
import dev.langchain4j.mcp.client.McpClient;
import dev.langchain4j.mcp.client.transport.McpTransport;
import dev.langchain4j.mcp.protocol.McpClientMessage;
import dev.langchain4j.service.tool.ToolExecutionResult;
import io.temporal.activity.ActivityOptions;
import io.temporal.common.RetryOptions;
import io.temporal.failure.ActivityFailure;
import io.temporal.failure.ApplicationFailure;
import io.temporal.langchain4j.internal.Failures;
import io.temporal.langchain4j.internal.McpCodec;
import io.temporal.testing.TestActivityEnvironment;
import java.lang.reflect.Proxy;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/** Worker-side MCP client lifecycle, cancellation and blocking fallback. */
@Timeout(30)
class McpActivitiesImplTest {

  private static final ActivityOptions OPTIONS =
      ActivityOptions.newBuilder()
          .setStartToCloseTimeout(Duration.ofSeconds(10))
          .setHeartbeatTimeout(Duration.ofMillis(300))
          .setRetryOptions(RetryOptions.newBuilder().setMaximumAttempts(1).build())
          .build();
  // No heartbeats, so only the interruption can cancel the call.
  private static final ActivityOptions NO_HEARTBEATS =
      ActivityOptions.newBuilder(OPTIONS).setHeartbeatTimeout(Duration.ZERO).build();

  private final AtomicInteger created = new AtomicInteger();
  private final AtomicInteger closed = new AtomicInteger();
  private final CountDownLatch releaseCancel = new CountDownLatch(1);
  private volatile boolean blockCancel;
  private final CompletableFuture<ToolExecutionResult> pending =
      new CompletableFuture<>() {
        @Override
        public boolean cancel(boolean mayInterruptIfRunning) {
          if (blockCancel) {
            // As DefaultMcpClient blocks while it notifies the server.
            try {
              releaseCancel.await(10, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
          }
          return super.cancel(mayInterruptIfRunning);
        }
      };
  private final AtomicInteger asyncCalls = new AtomicInteger();
  private final AtomicInteger listCalls = new AtomicInteger();
  private volatile boolean listFails;
  private volatile Map<String, Object> toolMetadata = Map.of();
  private volatile Error executionError;
  private volatile long asyncDelayMillis;
  private final CountDownLatch releaseClose = new CountDownLatch(1);
  private volatile boolean blockClose;
  private volatile boolean asyncSupported = true;
  private final CountDownLatch callStarted = new CountDownLatch(1);
  private volatile Thread activityThread;
  private TestActivityEnvironment environment;

  @BeforeEach
  void setUp() {
    environment = TestActivityEnvironment.newInstance();
  }

  @AfterEach
  void tearDown() {
    environment.close();
  }

  /** An MCP client with one tool, whose asynchronous calls never complete. */
  private McpClient newClient() {
    created.incrementAndGet();
    return (McpClient)
        Proxy.newProxyInstance(
            McpClient.class.getClassLoader(),
            new Class<?>[] {McpClient.class},
            (proxy, method, args) ->
                switch (method.getName()) {
                  case "key" -> "fake";
                  case "listTools" -> {
                    listCalls.incrementAndGet();
                    if (listFails) {
                      throw new IllegalStateException("listing failed");
                    }
                    yield List.of(
                        ToolSpecification.builder()
                            .name("wait")
                            .description("Waits")
                            .metadata(toolMetadata)
                            .build());
                  }
                  case "executeToolAsync" -> {
                    asyncCalls.incrementAndGet();
                    if (executionError != null) {
                      throw executionError;
                    }
                    activityThread = Thread.currentThread();
                    callStarted.countDown();
                    // A slow dispatch, during which the cancellation arrives.
                    sleep(asyncDelayMillis);
                    yield asyncSupported
                        ? pending
                        : AsyncNotSupported.failedFuture(McpClient.class, "executeToolAsync");
                  }
                  case "executeTool" ->
                      ToolExecutionResult.builder().resultText("blocking").build();
                  case "close" -> {
                    if (blockClose) {
                      // As a client that waits for its server or process to stop.
                      releaseClose.await(10, TimeUnit.SECONDS);
                    }
                    closed.incrementAndGet();
                    yield null;
                  }
                  case "hashCode" -> System.identityHashCode(proxy);
                  case "equals" -> proxy == args[0];
                  case "toString" -> "fake MCP client";
                  default -> throw new UnsupportedOperationException(method.getName());
                });
  }

  private McpActivities register(McpActivitiesImpl impl) {
    environment.registerActivitiesImplementations(impl);
    return environment.newActivityStub(McpActivities.class, OPTIONS);
  }

  @Test
  void closesIdleClientsAndCreatesThemAgainAfterReopen() throws Exception {
    McpActivitiesImpl impl = new McpActivitiesImpl(Map.of("fake", this::newClient));
    McpActivities activities = register(impl);
    assertEquals(1, activities.listMcpTools(new ListMcpToolsInput("fake")).tools().size());
    activities.listMcpTools(new ListMcpToolsInput("fake"));
    assertEquals(1, created.get(), "a client is created once per worker");

    impl.close();
    awaitTrue(() -> closed.get() == 1, "the idle client is closed");
    // Calls during shutdown fail with a retryable error so another worker serves them.
    assertThrows(
        RuntimeException.class, () -> activities.listMcpTools(new ListMcpToolsInput("fake")));

    impl.reopen();
    activities.listMcpTools(new ListMcpToolsInput("fake"));
    assertEquals(2, created.get());
  }

  @Test
  void aCancellationCancelsTheCallAndReleasesTheActivity() {
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));
    environment.requestCancelActivity();

    assertThrows(
        RuntimeException.class,
        () -> activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}")));
    assertTrue(pending.isCancelled(), "the client's future, and so the server call, is cancelled");
  }

  @Test
  void aDefaultMcpClientListsTheToolsOnItsOwnWorkerBeforeTheCall() {
    // As on a worker that didn't run the discovery: DefaultMcpClient builds the Mcp-Param-*
    // headers from its own tool list, so it lists the tools before it sends the call.
    List<String> methods = new CopyOnWriteArrayList<>();
    McpActivities activities =
        register(
            new McpActivitiesImpl(
                Map.of(
                    "fake",
                    () ->
                        DefaultMcpClient.builder()
                            .key("fake")
                            .protocolVersion("2025-11-25")
                            .transport(fakeTransport(methods))
                            .build())));

    activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
    assertEquals(List.of("TOOLS_LIST", "TOOLS_CALL"), methods);
  }

  @Test
  void anotherClientRunsAKnownToolWithoutListingIt() {
    // A custom client may run a tool it already knows without a list; a failing list must not
    // stop the call, which would otherwise be retried without ever running.
    asyncSupported = false;
    listFails = true;
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));

    activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
    assertEquals(0, listCalls.get(), "the tools are not listed for a client that doesn't need it");
    assertEquals(1, asyncCalls.get());
  }

  /** A transport that answers like an MCP server with one tool and records the methods called. */
  private static McpTransport fakeTransport(List<String> methods) {
    return (McpTransport)
        Proxy.newProxyInstance(
            McpTransport.class.getClassLoader(),
            new Class<?>[] {McpTransport.class},
            (proxy, method, args) ->
                switch (method.getName()) {
                  case "sendInitializeRequest" ->
                      CompletableFuture.completedFuture(
                          "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":"
                              + "\"2025-11-25\",\"capabilities\":{\"tools\":{}},"
                              + "\"serverInfo\":{\"name\":\"fake\",\"version\":\"1\"}}}");
                  case "sendRequest" -> {
                    McpClientMessage message =
                        args[0] instanceof McpCallContext context
                            ? context.message()
                            : (McpClientMessage) args[0];
                    String name = message.method.name();
                    methods.add(name);
                    yield CompletableFuture.completedFuture(
                        name.equals("TOOLS_LIST")
                            ? "{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":"
                                + "\"wait\",\"inputSchema\":{\"type\":\"object\"}}]}}"
                            : "{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"content\":"
                                + "[{\"type\":\"text\",\"text\":\"done\"}]}}");
                  }
                  case "hashCode" -> System.identityHashCode(proxy);
                  case "equals" -> proxy == args[0];
                  case "toString" -> "fake MCP transport";
                  case "requiresCancellationNotification" -> false;
                  default -> null;
                });
  }

  @Test
  void toolsWhoseMetadataCannotCrossTheActivityBoundaryAreRefusedWithoutRetries() {
    toolMetadata = Map.of("raw", new byte[] {1, 2});
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));

    ActivityFailure failure =
        assertThrows(
            ActivityFailure.class, () -> activities.listMcpTools(new ListMcpToolsInput("fake")));
    ApplicationFailure cause = (ApplicationFailure) failure.getCause();
    assertEquals(McpCodec.UNSUPPORTED_RESULT, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertTrue(cause.getOriginalMessage().contains("'raw'"), cause.getOriginalMessage());
  }

  @Test
  void anErrorThrownByTheClientIsSanitized() {
    executionError = new AssertionError("token: secret");
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));

    ActivityFailure failure =
        assertThrows(
            ActivityFailure.class,
            () -> activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}")));
    ApplicationFailure cause = (ApplicationFailure) failure.getCause();
    assertEquals(Failures.MCP_ERROR, cause.getType());
    assertFalse(cause.getOriginalMessage().contains("secret"), cause.getOriginalMessage());
    assertNull(cause.getCause());
  }

  @Test
  void usesTheBlockingCallWhenTheClientHasNoAsynchronousOne() {
    asyncSupported = false;
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));

    CallMcpToolOutput output =
        activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
    assertTrue(output.contents().contains("blocking"), output.contents());
  }

  @Test
  void anInterruptedCallIsCancelled() throws Exception {
    McpActivitiesImpl impl = new McpActivitiesImpl(Map.of("fake", this::newClient));
    environment.registerActivitiesImplementations(impl);
    McpActivities activities = environment.newActivityStub(McpActivities.class, NO_HEARTBEATS);
    Thread thread =
        new Thread(
            () -> {
              try {
                activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
              } catch (RuntimeException expected) {
                // The interrupted attempt fails.
              }
            });
    thread.start();
    assertTrue(callStarted.await(10, TimeUnit.SECONDS));
    // As a worker's shutdownNow() interrupts its activity threads.
    activityThread.interrupt();
    thread.join(10_000);
    awaitTrue(pending::isCancelled, "the interrupted call is cancelled on the client");
  }

  @Test
  void anInterruptedCallReleasesTheActivityWhileTheCancellationBlocks() throws Exception {
    blockCancel = true;
    McpActivitiesImpl impl = new McpActivitiesImpl(Map.of("fake", this::newClient));
    environment.registerActivitiesImplementations(impl);
    McpActivities activities = environment.newActivityStub(McpActivities.class, NO_HEARTBEATS);
    Thread caller =
        new Thread(
            () -> {
              try {
                activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
              } catch (RuntimeException expected) {
                // The interrupted attempt fails.
              }
            });
    caller.start();
    assertTrue(callStarted.await(10, TimeUnit.SECONDS));
    activityThread.interrupt();
    caller.join(5_000);
    assertFalse(caller.isAlive(), "the activity ends although cancelling the call still blocks");
    releaseCancel.countDown();
    awaitTrue(pending::isCancelled, "the call is still cancelled");
  }

  @Test
  void aCancellationDuringClientCreationDoesNotStartTheCall() {
    McpActivities activities =
        register(
            new McpActivitiesImpl(
                Map.of(
                    "fake",
                    () -> {
                      // Slow client setup, longer than the heartbeat timeout's ticks.
                      sleep(1_000);
                      return newClient();
                    })));
    environment.requestCancelActivity();

    assertThrows(
        RuntimeException.class,
        () -> activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}")));
    assertEquals(0, asyncCalls.get(), "no tool call is sent after the cancellation");
  }

  @Test
  void aResultThatCannotCrossTheActivityBoundaryIsRefusedWithoutRetries() {
    pending.complete(
        ToolExecutionResult.builder()
            .resultText("bytes")
            .result(Map.of("data", new byte[] {1, 2}))
            .build());
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));

    ActivityFailure failure =
        assertThrows(
            ActivityFailure.class,
            () -> activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}")));
    ApplicationFailure cause = (ApplicationFailure) failure.getCause();
    assertEquals(McpCodec.UNSUPPORTED_RESULT, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertTrue(cause.getOriginalMessage().contains("byte[]"), cause.getOriginalMessage());
  }

  @Test
  void aCancellationDuringDispatchReleasesTheActivityWhileTheCancellationBlocks() throws Exception {
    blockCancel = true;
    asyncDelayMillis = 1_000;
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));
    environment.requestCancelActivity();
    Thread caller =
        new Thread(
            () -> {
              try {
                activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
              } catch (RuntimeException expected) {
                // The cancelled attempt fails.
              }
            });
    caller.start();
    caller.join(5_000);
    assertFalse(caller.isAlive(), "the activity ends although cancelling the call still blocks");
    assertEquals(1, asyncCalls.get(), "the cancellation arrived while the call was dispatched");
    releaseCancel.countDown();
    awaitTrue(pending::isCancelled, "the call is still cancelled");
  }

  @Test
  void aSlowClientCloseDoesNotDelayTheLastCallsResult() throws Exception {
    blockClose = true;
    McpActivitiesImpl impl = new McpActivitiesImpl(Map.of("fake", this::newClient));
    McpActivities activities = register(impl);
    CompletableFuture<CallMcpToolOutput> result =
        CompletableFuture.supplyAsync(
            () -> activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}")));
    assertTrue(callStarted.await(10, TimeUnit.SECONDS));
    // The worker shuts down while the call runs, so the call's end closes the client.
    impl.close();
    pending.complete(ToolExecutionResult.builder().resultText("done").build());

    CallMcpToolOutput output = result.get(5, TimeUnit.SECONDS);
    assertTrue(output.contents().contains("done"), output.contents());
    assertEquals(0, closed.get(), "the result came back while the client was still closing");
    releaseClose.countDown();
    awaitTrue(() -> closed.get() == 1, "the client is still closed");
  }

  @Test
  void aCancellationWhileWaitingReleasesTheActivityWhileTheCancellationBlocks() throws Exception {
    blockCancel = true;
    McpActivities activities = register(new McpActivitiesImpl(Map.of("fake", this::newClient)));
    Thread caller =
        new Thread(
            () -> {
              try {
                activities.callMcpTool(new CallMcpToolInput("fake", "call-1", "wait", "{}"));
              } catch (RuntimeException expected) {
                // The cancelled attempt fails.
              }
            });
    caller.start();
    assertTrue(callStarted.await(10, TimeUnit.SECONDS));
    // Reported by a heartbeat once the activity waits for the call.
    environment.requestCancelActivity();
    caller.join(5_000);
    assertFalse(caller.isAlive(), "the activity ends although cancelling the call still blocks");
    releaseCancel.countDown();
    awaitTrue(pending::isCancelled, "the call is still cancelled");
  }

  @Test
  void aCancellationDuringClientCreationDoesNotListTheTools() {
    McpActivities activities =
        register(
            new McpActivitiesImpl(
                Map.of(
                    "fake",
                    () -> {
                      // Slow client setup, longer than the heartbeat timeout's ticks.
                      sleep(1_000);
                      return newClient();
                    })));
    environment.requestCancelActivity();

    RuntimeException failure =
        assertThrows(
            RuntimeException.class, () -> activities.listMcpTools(new ListMcpToolsInput("fake")));
    assertEquals(0, listCalls.get(), "no discovery request is sent after the cancellation");
    assertFalse(
        failure.getCause() instanceof ApplicationFailure,
        "the cancellation is reported as such, not as an MCP failure: " + failure.getCause());
  }

  @Test
  void closingAnIdleClientDoesNotBlockTheShutdown() throws Exception {
    blockClose = true;
    McpActivitiesImpl impl = new McpActivitiesImpl(Map.of("fake", this::newClient));
    McpActivities activities = register(impl);
    activities.listMcpTools(new ListMcpToolsInput("fake"));

    Thread shutdown = new Thread(impl::close);
    shutdown.start();
    shutdown.join(5_000);
    assertFalse(
        shutdown.isAlive(), "the shutdown returns although closing the client still blocks");
    releaseClose.countDown();
    awaitTrue(() -> closed.get() == 1, "the client is still closed");
  }

  private static void sleep(long millis) {
    try {
      Thread.sleep(millis);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    }
  }

  private static void awaitTrue(BooleanSupplier condition, String message)
      throws InterruptedException {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
    while (!condition.getAsBoolean() && System.nanoTime() < deadline) {
      Thread.sleep(10);
    }
    assertTrue(condition.getAsBoolean(), message);
  }
}
