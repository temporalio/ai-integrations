package io.temporal.springai.activity;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import io.modelcontextprotocol.client.McpSyncClient;
import io.modelcontextprotocol.spec.McpSchema;
import io.temporal.activity.ActivityOptions;
import io.temporal.common.RetryOptions;
import io.temporal.failure.CanceledFailure;
import io.temporal.springai.mcp.McpClientActivity;
import io.temporal.springai.mcp.McpClientActivityImpl;
import io.temporal.springai.model.ChatModelTypes;
import io.temporal.springai.model.EmbeddingModelTypes;
import io.temporal.springai.model.VectorStoreTypes;
import io.temporal.springai.util.MessagePartsCodec;
import io.temporal.testing.TestActivityEnvironment;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.mockito.stubbing.Answer;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;

/**
 * Every model, tool, embedding and vector store Activity heartbeats while its call runs when it has
 * a heartbeat timeout, so a cancel reaches it: once the blocked call returns, the Activity fails as
 * cancelled instead of returning the result. Without a heartbeat timeout a cancel can't reach a
 * running call, so its result comes back.
 */
class ActivityHeartbeatCancellationTest {

  private final CountDownLatch blocked = new CountDownLatch(1);
  private final CountDownLatch release = new CountDownLatch(1);
  private final AtomicInteger calls = new AtomicInteger();
  private TestActivityEnvironment env;

  @BeforeEach
  void setUp() {
    env = TestActivityEnvironment.newInstance();
    ChatModel chatModel = mock(ChatModel.class);
    when(chatModel.call(any(Prompt.class)))
        .thenAnswer(
            blockThen(
                ChatResponse.builder()
                    .generations(List.of(new Generation(new AssistantMessage("late"))))
                    .build()));
    EmbeddingModel embeddingModel = mock(EmbeddingModel.class);
    when(embeddingModel.embed(anyString())).thenAnswer(blockThen(new float[] {1f}));
    when(embeddingModel.embedForResponse(anyList()))
        .thenAnswer(blockThen(new EmbeddingResponse(List.of(new Embedding(new float[] {1f}, 0)))));
    when(embeddingModel.dimensions()).thenAnswer(blockThen(1));
    VectorStore vectorStore = mock(VectorStore.class);
    doAnswer(blockThen(null)).when(vectorStore).add(anyList());
    doAnswer(blockThen(null)).when(vectorStore).delete(anyList());
    when(vectorStore.similaritySearch(any(SearchRequest.class)))
        .thenAnswer(blockThen(List.of(new Document("found"))));
    McpSyncClient mcpClient = mock(McpSyncClient.class);
    when(mcpClient.getClientInfo()).thenReturn(new McpSchema.Implementation("tools", "1.0"));
    when(mcpClient.callTool(any()))
        .thenAnswer(
            blockThen(
                McpSchema.CallToolResult.builder()
                    .content(List.of(new McpSchema.TextContent("late")))
                    .build()));
    when(mcpClient.listTools())
        .thenAnswer(blockThen(new McpSchema.ListToolsResult(List.of(), null)));
    env.registerActivitiesImplementations(
        new ChatModelActivityImpl(chatModel),
        new EmbeddingModelActivityImpl(embeddingModel),
        new VectorStoreActivityImpl(vectorStore),
        new McpClientActivityImpl(List.of(mcpClient)));
  }

  @AfterEach
  void tearDown() {
    release.countDown();
    env.close();
  }

  static Stream<Arguments> calls() {
    return Stream.of(
        call(
            "callChatModel",
            ChatModelActivity.class,
            a ->
                a.callChatModel(
                    new ChatModelTypes.ChatModelActivityInput(
                        null,
                        List.of(MessagePartsCodec.encode(new UserMessage("hi"))),
                        null,
                        List.of()))),
        call(
            "embed",
            EmbeddingModelActivity.class,
            a -> a.embed(new EmbeddingModelTypes.EmbedTextInput("hi"))),
        call(
            "embedBatch",
            EmbeddingModelActivity.class,
            a -> a.embedBatch(new EmbeddingModelTypes.EmbedBatchInput(List.of("hi")))),
        call("dimensions", EmbeddingModelActivity.class, EmbeddingModelActivity::dimensions),
        call(
            "addDocuments",
            VectorStoreActivity.class,
            a -> {
              a.addDocuments(
                  new VectorStoreTypes.AddDocumentsInput(
                      List.of(new VectorStoreTypes.Document("1", "text"))));
              return "added";
            }),
        call(
            "deleteByIds",
            VectorStoreActivity.class,
            a -> {
              a.deleteByIds(new VectorStoreTypes.DeleteByIdsInput(List.of("1")));
              return "deleted";
            }),
        call(
            "similaritySearch",
            VectorStoreActivity.class,
            a -> a.similaritySearch(new VectorStoreTypes.SearchInput("query", 1))),
        call(
            "callTool",
            McpClientActivity.class,
            a -> a.callTool("tools", new McpSchema.CallToolRequest("echo", Map.of()))),
        call("listTools", McpClientActivity.class, McpClientActivity::listTools));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("calls")
  <T> void aCancelReachesTheCallWhenAHeartbeatTimeoutIsSet(
      String name, Class<T> type, Function<T, Object> invoke) throws Exception {
    AtomicReference<Object> result = new AtomicReference<>();
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread caller = start(type, Duration.ofMillis(300), invoke, result, failure);

    cancelWhileBlocked(caller);

    assertNull(result.get(), name + " must not return the result of a cancelled call");
    assertNotNull(failure.get(), name + " must fail");
    assertTrue(hasCause(failure.get(), CanceledFailure.class), "not cancelled: " + failure.get());
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("calls")
  <T> void aCancelCantReachTheCallWithoutAHeartbeatTimeout(
      String name, Class<T> type, Function<T, Object> invoke) throws Exception {
    AtomicReference<Object> result = new AtomicReference<>();
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread caller = start(type, null, invoke, result, failure);

    cancelWhileBlocked(caller);

    assertNull(failure.get(), name + " failed: " + failure.get());
    assertNotNull(result.get(), name + " returns its result");
  }

  private <T> Thread start(
      Class<T> type,
      Duration heartbeatTimeout,
      Function<T, Object> invoke,
      AtomicReference<Object> result,
      AtomicReference<Throwable> failure) {
    ActivityOptions.Builder options =
        ActivityOptions.newBuilder()
            .setStartToCloseTimeout(Duration.ofSeconds(30))
            .setRetryOptions(RetryOptions.newBuilder().setMaximumAttempts(1).build());
    if (heartbeatTimeout != null) {
      options.setHeartbeatTimeout(heartbeatTimeout);
    }
    T activity = env.newActivityStub(type, options.build());
    Thread caller =
        new Thread(
            () -> {
              try {
                result.set(invoke.apply(activity));
              } catch (Throwable t) {
                failure.set(t);
              }
            });
    caller.start();
    return caller;
  }

  private void cancelWhileBlocked(Thread caller) throws InterruptedException {
    assertTrue(blocked.await(10, TimeUnit.SECONDS), "the call must be running before the cancel");
    env.requestCancelActivity();
    // Two heartbeat periods: the first heartbeat goes out 150 ms into the call.
    Thread.sleep(600);
    assertTrue(caller.isAlive(), "the call is still running");
    release.countDown();
    caller.join(10_000);
    assertFalse(caller.isAlive(), "the activity returns once the call returns");
  }

  private <R> Answer<R> blockThen(R value) {
    return invocation -> {
      calls.incrementAndGet();
      blocked.countDown();
      if (!release.await(30, TimeUnit.SECONDS)) {
        throw new IllegalStateException("never released");
      }
      return value;
    };
  }

  private static boolean hasCause(Throwable error, Class<? extends Throwable> type) {
    for (Throwable t = error; t != null; t = t.getCause()) {
      if (type.isInstance(t)) {
        return true;
      }
    }
    return false;
  }

  private static <T> Arguments call(String name, Class<T> type, Function<T, Object> invoke) {
    return Arguments.of(name, type, invoke);
  }
}
