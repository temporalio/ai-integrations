package io.temporal.springai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import io.modelcontextprotocol.client.McpSyncClient;
import io.modelcontextprotocol.spec.McpSchema;
import io.temporal.activity.ActivityOptions;
import io.temporal.api.history.v1.ActivityTaskScheduledEventAttributes;
import io.temporal.api.history.v1.HistoryEvent;
import io.temporal.client.WorkflowClient;
import io.temporal.client.WorkflowOptions;
import io.temporal.client.WorkflowStub;
import io.temporal.common.RetryOptions;
import io.temporal.common.WorkflowExecutionHistory;
import io.temporal.springai.activity.ChatModelActivityImpl;
import io.temporal.springai.chat.TemporalChatClient;
import io.temporal.springai.mcp.ActivityMcpClient;
import io.temporal.springai.mcp.McpClientActivityImpl;
import io.temporal.springai.model.ActivityChatModel;
import io.temporal.testing.TestWorkflowEnvironment;
import io.temporal.testing.WorkflowReplayer;
import io.temporal.worker.Worker;
import io.temporal.workflow.WorkflowInterface;
import io.temporal.workflow.WorkflowMethod;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;

/**
 * The plugin's default chat and MCP Activity options carry a 10-second heartbeat timeout, a zero
 * one turns heartbeats off, and histories recorded before the default replay with it.
 */
class HeartbeatTimeoutDefaultsTest {

  private static final String TASK_QUEUE = "test-spring-ai-heartbeat";

  private TestWorkflowEnvironment testEnv;
  private WorkflowClient client;

  @BeforeEach
  void setUp() {
    testEnv = TestWorkflowEnvironment.newInstance();
    client = testEnv.getWorkflowClient();
  }

  @AfterEach
  void tearDown() {
    testEnv.close();
  }

  @Test
  void defaultChatOptionsHaveATenSecondHeartbeatTimeout() {
    assertEquals(
        Duration.ofSeconds(10), ActivityChatModel.defaultActivityOptions().getHeartbeatTimeout());

    String workflowId = runChat(ChatWorkflowImpl.class);

    assertEquals(Duration.ofSeconds(10), scheduledHeartbeatTimeout(workflowId, "CallChatModel"));
  }

  @Test
  void aZeroHeartbeatTimeoutTurnsChatHeartbeatsOff() {
    String workflowId = runChat(NoHeartbeatChatWorkflowImpl.class);

    assertEquals(Duration.ZERO, scheduledHeartbeatTimeout(workflowId, "CallChatModel"));
  }

  @Test
  void defaultMcpOptionsHaveATenSecondHeartbeatTimeout() {
    assertEquals(
        Duration.ofSeconds(10), ActivityMcpClient.defaultActivityOptions().getHeartbeatTimeout());

    String workflowId = runMcp(McpWorkflowImpl.class);

    assertEquals(
        Duration.ofSeconds(10), scheduledHeartbeatTimeout(workflowId, "MCP-Client-CallTool"));
  }

  @Test
  void chatHistoryWithoutAHeartbeatTimeoutReplaysWithTheDefault() throws Exception {
    String workflowId = runChat(PreviousDefaultsChatWorkflowImpl.class);
    WorkflowExecutionHistory history = client.fetchHistory(workflowId);
    assertEquals(Duration.ZERO, scheduledHeartbeatTimeout(workflowId, "CallChatModel"));

    WorkflowReplayer.replayWorkflowExecution(history, ChatWorkflowImpl.class);
  }

  @Test
  void mcpHistoryWithoutAHeartbeatTimeoutReplaysWithTheDefault() throws Exception {
    String workflowId = runMcp(PreviousDefaultsMcpWorkflowImpl.class);
    WorkflowExecutionHistory history = client.fetchHistory(workflowId);
    assertEquals(Duration.ZERO, scheduledHeartbeatTimeout(workflowId, "MCP-Client-CallTool"));

    WorkflowReplayer.replayWorkflowExecution(history, McpWorkflowImpl.class);
  }

  private String runChat(Class<? extends ChatWorkflow> workflowType) {
    Worker worker = testEnv.newWorker(TASK_QUEUE);
    worker.registerWorkflowImplementationTypes(workflowType);
    worker.registerActivitiesImplementations(new ChatModelActivityImpl(new FixedChatModel()));
    testEnv.start();
    ChatWorkflow workflow =
        client.newWorkflowStub(
            ChatWorkflow.class, WorkflowOptions.newBuilder().setTaskQueue(TASK_QUEUE).build());
    assertEquals("ok", workflow.chat("hi"));
    return WorkflowStub.fromTyped(workflow).getExecution().getWorkflowId();
  }

  private String runMcp(Class<? extends McpWorkflow> workflowType) {
    McpSyncClient mcpClient = mock(McpSyncClient.class);
    when(mcpClient.getClientInfo()).thenReturn(new McpSchema.Implementation("tools", "1.0"));
    when(mcpClient.callTool(any()))
        .thenReturn(
            McpSchema.CallToolResult.builder()
                .content(List.of(new McpSchema.TextContent("ok")))
                .build());
    Worker worker = testEnv.newWorker(TASK_QUEUE);
    worker.registerWorkflowImplementationTypes(workflowType);
    worker.registerActivitiesImplementations(new McpClientActivityImpl(List.of(mcpClient)));
    testEnv.start();
    McpWorkflow workflow =
        client.newWorkflowStub(
            McpWorkflow.class, WorkflowOptions.newBuilder().setTaskQueue(TASK_QUEUE).build());
    workflow.callTool();
    return WorkflowStub.fromTyped(workflow).getExecution().getWorkflowId();
  }

  private Duration scheduledHeartbeatTimeout(String workflowId, String activityType) {
    for (HistoryEvent event : client.fetchHistory(workflowId).getHistory().getEventsList()) {
      if (event.hasActivityTaskScheduledEventAttributes()) {
        ActivityTaskScheduledEventAttributes attributes =
            event.getActivityTaskScheduledEventAttributes();
        if (activityType.equals(attributes.getActivityType().getName())) {
          var timeout = attributes.getHeartbeatTimeout();
          return Duration.ofSeconds(timeout.getSeconds(), timeout.getNanos());
        }
      }
    }
    throw new AssertionError("no " + activityType + " activity was scheduled");
  }

  /** The chat Activity options the plugin used before the heartbeat default. */
  private static ActivityOptions previousChatDefaults() {
    return ActivityOptions.newBuilder()
        .setStartToCloseTimeout(ActivityChatModel.DEFAULT_TIMEOUT)
        .setRetryOptions(
            RetryOptions.newBuilder()
                .setMaximumAttempts(ActivityChatModel.DEFAULT_MAX_ATTEMPTS)
                .setDoNotRetry(
                    ActivityChatModel.DEFAULT_NON_RETRYABLE_ERROR_TYPES.toArray(new String[0]))
                .build())
        .build();
  }

  @WorkflowInterface
  public interface ChatWorkflow {
    @WorkflowMethod
    String chat(String message);
  }

  public static class ChatWorkflowImpl implements ChatWorkflow {
    @Override
    public String chat(String message) {
      return chat(ActivityChatModel.forDefault(), message);
    }

    static String chat(ActivityChatModel model, String message) {
      ChatClient chat = TemporalChatClient.builder(model).build();
      return chat.prompt().user(message).call().content();
    }
  }

  public static class NoHeartbeatChatWorkflowImpl implements ChatWorkflow {
    @Override
    public String chat(String message) {
      ActivityOptions options =
          ActivityOptions.newBuilder(ActivityChatModel.defaultActivityOptions())
              .setHeartbeatTimeout(Duration.ZERO)
              .build();
      return ChatWorkflowImpl.chat(ActivityChatModel.forDefault(options), message);
    }
  }

  public static class PreviousDefaultsChatWorkflowImpl implements ChatWorkflow {
    @Override
    public String chat(String message) {
      return ChatWorkflowImpl.chat(ActivityChatModel.forDefault(previousChatDefaults()), message);
    }
  }

  @WorkflowInterface
  public interface McpWorkflow {
    @WorkflowMethod
    void callTool();
  }

  public static class McpWorkflowImpl implements McpWorkflow {
    @Override
    public void callTool() {
      callTool(ActivityMcpClient.create());
    }

    static void callTool(ActivityMcpClient mcp) {
      mcp.callTool("tools", new McpSchema.CallToolRequest("echo", Map.of()));
    }
  }

  public static class PreviousDefaultsMcpWorkflowImpl implements McpWorkflow {
    @Override
    public void callTool() {
      McpWorkflowImpl.callTool(
          ActivityMcpClient.create(
              ActivityOptions.newBuilder()
                  .setStartToCloseTimeout(ActivityMcpClient.DEFAULT_TIMEOUT)
                  .setRetryOptions(
                      RetryOptions.newBuilder()
                          .setMaximumAttempts(ActivityMcpClient.DEFAULT_MAX_ATTEMPTS)
                          .setDoNotRetry(
                              ActivityMcpClient.DEFAULT_NON_RETRYABLE_ERROR_TYPES.toArray(
                                  new String[0]))
                          .build())
                  .build()));
    }
  }

  private static class FixedChatModel implements ChatModel {
    @Override
    public ChatResponse call(Prompt prompt) {
      return ChatResponse.builder()
          .generations(List.of(new Generation(new AssistantMessage("ok"))))
          .build();
    }

    @Override
    public reactor.core.publisher.Flux<ChatResponse> stream(Prompt prompt) {
      throw new UnsupportedOperationException();
    }
  }
}
