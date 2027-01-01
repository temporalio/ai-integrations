package io.temporal.springai.mcp;

import io.modelcontextprotocol.client.McpSyncClient;
import io.modelcontextprotocol.spec.McpError;
import io.modelcontextprotocol.spec.McpSchema;
import io.temporal.failure.ApplicationFailure;
import io.temporal.serviceclient.CheckedExceptionWrapper;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * Implementation of {@link McpClientActivity} that delegates to Spring AI MCP clients.
 *
 * <p>This activity provides durable access to MCP servers. It is automatically registered by the
 * plugin when MCP clients are available in the Spring context.
 */
public class McpClientActivityImpl implements McpClientActivity {

  /** JSON-RPC errors that the server repeats for the same tool call. */
  private static final Set<Integer> CALL_TOOL_NON_RETRYABLE_CODES =
      Set.of(
          McpSchema.ErrorCodes.PARSE_ERROR,
          McpSchema.ErrorCodes.INVALID_REQUEST,
          McpSchema.ErrorCodes.METHOD_NOT_FOUND,
          McpSchema.ErrorCodes.INVALID_PARAMS);

  /**
   * JSON-RPC errors that the server repeats for the same listing. {@code INVALID_PARAMS} is not one
   * of them: {@link McpSyncClient#listTools()} follows pagination cursors, servers reject an
   * expired cursor with that code, and a new attempt starts again from the first page.
   */
  private static final Set<Integer> LIST_TOOLS_NON_RETRYABLE_CODES =
      Set.of(
          McpSchema.ErrorCodes.PARSE_ERROR,
          McpSchema.ErrorCodes.INVALID_REQUEST,
          McpSchema.ErrorCodes.METHOD_NOT_FOUND);

  private final Map<String, McpSyncClient> mcpClients;

  /**
   * Creates an activity implementation with the given MCP clients.
   *
   * @param mcpClients list of MCP sync clients from Spring context
   */
  public McpClientActivityImpl(List<McpSyncClient> mcpClients) {
    this.mcpClients =
        mcpClients.stream()
            .collect(
                Collectors.toMap(
                    c -> c.getClientInfo().name(),
                    c -> c,
                    (existing, duplicate) -> {
                      throw new IllegalArgumentException(
                          "Duplicate MCP client name: '"
                              + existing.getClientInfo().name()
                              + "'. Each MCP client must have a unique name.");
                    }));
  }

  @Override
  public Map<String, McpSchema.ServerCapabilities> getServerCapabilities() {
    return mcpClients.entrySet().stream()
        .collect(Collectors.toMap(Map.Entry::getKey, e -> e.getValue().getServerCapabilities()));
  }

  @Override
  public Map<String, McpSchema.Implementation> getClientInfo() {
    return mcpClients.entrySet().stream()
        .collect(Collectors.toMap(Map.Entry::getKey, e -> e.getValue().getClientInfo()));
  }

  @Override
  public McpSchema.CallToolResult callTool(String clientName, McpSchema.CallToolRequest request) {
    McpSyncClient client = mcpClients.get(clientName);
    if (client == null) {
      throw ApplicationFailure.newBuilder()
          .setType("ClientNotFound")
          .setMessage(
              "MCP client '"
                  + clientName
                  + "' not found. Available clients: "
                  + mcpClients.keySet())
          .setNonRetryable(true)
          .build();
    }
    try {
      return client.callTool(request);
    } catch (RuntimeException e) {
      throw classify(clientName, e, CALL_TOOL_NON_RETRYABLE_CODES);
    }
  }

  @Override
  public Map<String, McpSchema.ListToolsResult> listTools() {
    return mcpClients.entrySet().stream()
        .collect(
            Collectors.toMap(
                Map.Entry::getKey,
                e -> {
                  try {
                    return e.getValue().listTools();
                  } catch (RuntimeException ex) {
                    throw classify(e.getKey(), ex, LIST_TOOLS_NON_RETRYABLE_CODES);
                  }
                }));
  }

  /**
   * Fails the activity non-retryably when the MCP server rejected the request with one of the given
   * JSON-RPC protocol error codes, which retrying the same request cannot fix. Any other error,
   * including transport failures, is returned as is so the activity retry policy still applies.
   */
  private static RuntimeException classify(
      String clientName, RuntimeException error, Set<Integer> nonRetryableCodes) {
    Throwable cause = error;
    for (int depth = 0; cause != null && depth < 16; depth++) {
      if (cause instanceof McpError mcpError && hasCode(mcpError, nonRetryableCodes)) {
        // Keep the type Temporal would assign to the original exception, including wrappers.
        String failureType = CheckedExceptionWrapper.unwrap(error).getClass().getName();
        return ApplicationFailure.newNonRetryableFailureWithCause(
            "MCP client '" + clientName + "' rejected the request: " + error.getMessage(),
            failureType,
            error);
      }
      cause = cause.getCause();
    }
    return error;
  }

  private static boolean hasCode(McpError error, Set<Integer> codes) {
    return error.getJsonRpcError() != null
        && error.getJsonRpcError().code() != null
        && codes.contains(error.getJsonRpcError().code());
  }
}
