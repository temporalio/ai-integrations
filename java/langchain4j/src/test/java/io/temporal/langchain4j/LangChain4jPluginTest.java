package io.temporal.langchain4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.mcp.client.McpClient;
import io.temporal.activity.ActivityOptions;
import io.temporal.common.RetryOptions;
import io.temporal.langchain4j.activity.ListMcpToolsInput;
import io.temporal.langchain4j.activity.McpActivities;
import io.temporal.langchain4j.activity.McpActivitiesImpl;
import io.temporal.testing.TestActivityEnvironment;
import io.temporal.testing.TestWorkflowEnvironment;
import io.temporal.worker.WorkerFactory;
import java.lang.reflect.Proxy;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/** The plugin's MCP client lifecycle across worker factories. */
@Timeout(30)
class LangChain4jPluginTest {

  private final AtomicInteger closed = new AtomicInteger();
  private TestWorkflowEnvironment workflows;
  private TestActivityEnvironment activities;

  @BeforeEach
  void setUp() {
    workflows = TestWorkflowEnvironment.newInstance();
    activities = TestActivityEnvironment.newInstance();
  }

  @AfterEach
  void tearDown() {
    activities.close();
    workflows.close();
  }

  private McpClient newClient() {
    return (McpClient)
        Proxy.newProxyInstance(
            McpClient.class.getClassLoader(),
            new Class<?>[] {McpClient.class},
            (proxy, method, args) ->
                switch (method.getName()) {
                  case "listTools" ->
                      List.of(ToolSpecification.builder().name("t").description("T").build());
                  case "close" -> {
                    closed.incrementAndGet();
                    yield null;
                  }
                  case "hashCode" -> System.identityHashCode(proxy);
                  case "equals" -> proxy == args[0];
                  case "toString" -> "fake MCP client";
                  default -> throw new UnsupportedOperationException(method.getName());
                });
  }

  @Test
  void mcpClientsStayOpenUntilTheLastFactoryShutsDown() throws Exception {
    McpActivitiesImpl mcp = new McpActivitiesImpl(Map.of("fake", this::newClient));
    LangChain4jPlugin plugin = new LangChain4jPlugin(LangChain4jPlugin.newBuilder(), mcp);
    activities.registerActivitiesImplementations(mcp);
    McpActivities stub =
        activities.newActivityStub(
            McpActivities.class,
            ActivityOptions.newBuilder()
                .setStartToCloseTimeout(Duration.ofSeconds(10))
                .setRetryOptions(RetryOptions.newBuilder().setMaximumAttempts(1).build())
                .build());
    WorkerFactory first = WorkerFactory.newInstance(workflows.getWorkflowClient());
    WorkerFactory second = WorkerFactory.newInstance(workflows.getWorkflowClient());

    plugin.startWorkerFactory(first, factory -> {});
    plugin.startWorkerFactory(second, factory -> {});
    stub.listMcpTools(new ListMcpToolsInput("fake"));

    plugin.shutdownWorkerFactory(first, factory -> {});
    // shutdown() followed by shutdownNow() calls the plugin twice for the same factory.
    plugin.shutdownWorkerFactory(first, factory -> {});
    stub.listMcpTools(new ListMcpToolsInput("fake"));
    assertEquals(0, closed.get(), "the second factory still serves MCP calls");

    plugin.shutdownWorkerFactory(second, factory -> {});
    long deadline = System.nanoTime() + 5_000_000_000L;
    while (closed.get() == 0 && System.nanoTime() < deadline) {
      Thread.sleep(10);
    }
    assertEquals(1, closed.get(), "the client closes, on a thread of its own");
    assertThrows(RuntimeException.class, () -> stub.listMcpTools(new ListMcpToolsInput("fake")));
  }
}
