package io.temporal.springai.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import io.temporal.failure.ApplicationFailure;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import javax.annotation.Nullable;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.metadata.FinishReasonCategory;
import org.springframework.ai.content.Media;

/**
 * Serializable types for chat model activity requests and responses.
 *
 * <p>These records are designed to be serialized by Temporal's data converter and passed between
 * workflows and activities.
 */
public final class ChatModelTypes {

  /**
   * The name used for the default chat model when no {@code modelName} is specified on an activity
   * input or when {@link io.temporal.springai.model.ActivityChatModel#forDefault()} is called.
   * Lives here rather than on {@code SpringAiPlugin} so both the activity impl and the plugin can
   * reference it without the activity package importing the plugin package.
   */
  public static final String DEFAULT_MODEL_NAME = "default";

  /**
   * Maximum size, in bytes, of a single {@link Media} byte array carried across the chat activity
   * boundary. Bytes above this threshold land inside workflow history events, which have a fixed 2
   * MiB per-event limit on the Temporal server. 1 MiB leaves headroom for the rest of a chat
   * payload (messages, tool definitions, options).
   *
   * <p>Users who want to raise or lower the cap can set the system property {@code
   * io.temporal.springai.maxMediaBytes} to a positive integer before the chat activity runs; values
   * &lt;= 0 disable the guard entirely. For most workloads, pass media by URI instead — write the
   * bytes to a binary store from an activity, and pass only the URL across the conversation.
   */
  public static final long MAX_MEDIA_BYTES_IN_HISTORY =
      Long.getLong("io.temporal.springai.maxMediaBytes", 1L * 1024 * 1024);

  /** Failure type on the {@link ApplicationFailure} thrown by {@link #checkMediaSize(byte[])}. */
  public static final String MEDIA_SIZE_EXCEEDED_FAILURE_TYPE = "MediaSizeExceeded";

  /**
   * Throws a non-retryable {@link ApplicationFailure} if {@code data} exceeds {@link
   * #MAX_MEDIA_BYTES_IN_HISTORY}. Non-retryable because this is a permanent, programmer-level error
   * — retrying the same oversized payload will never succeed, and using a plain {@link
   * RuntimeException} here would cause the workflow task to be retried forever (or the activity to
   * churn through its {@code maxAttempts}) rather than surfacing the real problem. The failure
   * message points the caller at URI-based {@code Media}. Pass-through otherwise.
   */
  public static void checkMediaSize(byte[] data) {
    long limit = MAX_MEDIA_BYTES_IN_HISTORY;
    if (data != null && limit > 0 && data.length > limit) {
      throw ApplicationFailure.newNonRetryableFailure(
          "Media byte[] is "
              + data.length
              + " bytes, which exceeds the "
              + limit
              + "-byte limit for inline media in Temporal workflow history. Pass the media by "
              + "URI instead: store the bytes outside the workflow (e.g. S3) and construct "
              + "Media with a URI and an explicit deterministic name. Set the system property "
              + "'io.temporal.springai.maxMediaBytes' to override this limit (or 0 to disable).",
          MEDIA_SIZE_EXCEEDED_FAILURE_TYPE);
    }
  }

  private ChatModelTypes() {}

  /**
   * Input to the chat model activity.
   *
   * @param modelName the name of the chat model bean to use, or null for the activity-side default
   *     model
   * @param messages the conversation messages
   * @param modelOptions options for the chat model (temperature, max tokens, etc.), or null to use
   *     the chat model's own defaults
   * @param tools tool definitions the model may call
   */
  @JsonInclude(JsonInclude.Include.NON_NULL)
  @JsonIgnoreProperties(ignoreUnknown = true)
  public record ChatModelActivityInput(
      @JsonProperty("model_name") @Nullable String modelName,
      @JsonProperty("messages") List<Message> messages,
      @JsonProperty("model_options") @Nullable ModelOptions modelOptions,
      @JsonProperty("tools") List<FunctionTool> tools) {
    /** Creates input for the default chat model. */
    public ChatModelActivityInput(
        List<Message> messages, @Nullable ModelOptions modelOptions, List<FunctionTool> tools) {
      this(null, messages, modelOptions, tools);
    }
  }

  /**
   * Output from the chat model activity.
   *
   * @param generations the generated responses
   * @param metadata response metadata (model, usage, rate limits)
   */
  @JsonInclude(JsonInclude.Include.NON_NULL)
  @JsonIgnoreProperties(ignoreUnknown = true)
  public record ChatModelActivityOutput(
      @JsonProperty("generations") List<Generation> generations,
      @JsonProperty("metadata") ChatResponseMetadata metadata) {
    @JsonInclude(JsonInclude.Include.NON_NULL)
    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Generation(
        @JsonProperty("message") Message message,
        @JsonProperty("finish_reason") @Nullable String finishReason,
        @JsonProperty("finish_reason_category") @Nullable
            FinishReasonCategory finishReasonCategory) {
      public Generation(Message message, @Nullable String finishReason) {
        this(message, finishReason, null);
      }

      public Generation(Message message) {
        this(message, null, null);
      }
    }

    @JsonInclude(JsonInclude.Include.NON_NULL)
    @JsonIgnoreProperties(ignoreUnknown = true)
    public record ChatResponseMetadata(
        @JsonProperty("model") String model,
        @JsonProperty("rate_limit") RateLimit rateLimit,
        @JsonProperty("usage") Usage usage) {
      @JsonInclude(JsonInclude.Include.NON_NULL)
      @JsonIgnoreProperties(ignoreUnknown = true)
      public record RateLimit(
          @JsonProperty("request_limit") Long requestLimit,
          @JsonProperty("request_remaining") Long requestRemaining,
          @JsonProperty("request_reset") Duration requestReset,
          @JsonProperty("token_limit") Long tokenLimit,
          @JsonProperty("token_remaining") Long tokenRemaining,
          @JsonProperty("token_reset") Duration tokenReset) {}

      @JsonInclude(JsonInclude.Include.NON_NULL)
      @JsonIgnoreProperties(ignoreUnknown = true)
      public record Usage(
          @JsonProperty("prompt_tokens") Integer promptTokens,
          @JsonProperty("completion_tokens") Integer completionTokens,
          @JsonProperty("total_tokens") Integer totalTokens,
          @JsonProperty("cache_read_input_tokens") @Nullable Long cacheReadInputTokens,
          @JsonProperty("cache_write_input_tokens") @Nullable Long cacheWriteInputTokens) {
        public Usage(Integer promptTokens, Integer completionTokens, Integer totalTokens) {
          this(promptTokens, completionTokens, totalTokens, null, null);
        }
      }
    }
  }

  /** A message with Spring AI's ordered parts serialized using its own JSON codec. */
  public record Message(
      @JsonProperty("role") MessageType role,
      @JsonProperty("parts_json") String partsJson,
      @JsonProperty("metadata") Map<String, Object> metadata) {}

  /** A tool the model may call. */
  @JsonInclude(JsonInclude.Include.NON_NULL)
  @JsonIgnoreProperties(ignoreUnknown = true)
  public record FunctionTool(
      @JsonProperty("type") String type, @JsonProperty("function") Function function) {
    public FunctionTool(Function function) {
      this("function", function);
    }

    @JsonInclude(JsonInclude.Include.NON_NULL)
    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Function(
        @JsonProperty("name") String name,
        @JsonProperty("description") String description,
        @JsonProperty("json_schema") String jsonSchema) {}
  }

  /**
   * Model options for the chat request.
   *
   * <p>When {@code chatOptionsClass} and {@code chatOptionsJson} are both non-null, the activity
   * side attempts to rehydrate the caller's {@link
   * org.springframework.ai.chat.prompt.ChatOptions.Builder} by loading the class and
   * JSON-deserializing the blob. ChatClient customizers remain unbuilt until they are merged with
   * the selected worker model's defaults; directly supplied ChatOptions are also supported. That
   * path carries every field the caller set, including provider-specific ones like OpenAI {@code
   * reasoning_effort} or Anthropic thinking-budget settings. If class loading or deserialization
   * fails, or if the workflow side couldn't serialize the caller's options in the first place, the
   * common scalar fields on this record are used as a fallback.
   */
  @JsonInclude(JsonInclude.Include.NON_NULL)
  @JsonIgnoreProperties(ignoreUnknown = true)
  public record ModelOptions(
      @JsonProperty("model") String model,
      @JsonProperty("frequency_penalty") Double frequencyPenalty,
      @JsonProperty("max_tokens") Integer maxTokens,
      @JsonProperty("presence_penalty") Double presencePenalty,
      @JsonProperty("stop_sequences") List<String> stopSequences,
      @JsonProperty("temperature") Double temperature,
      @JsonProperty("top_k") Integer topK,
      @JsonProperty("top_p") Double topP,
      @JsonProperty("chat_options_class") String chatOptionsClass,
      @JsonProperty("chat_options_json") String chatOptionsJson) {

    /**
     * Convenience constructor for callers that only populate common scalar fields, keeping the
     * existing call sites (tests and the prior activity impl) working unchanged.
     */
    public ModelOptions(
        String model,
        Double frequencyPenalty,
        Integer maxTokens,
        Double presencePenalty,
        List<String> stopSequences,
        Double temperature,
        Integer topK,
        Double topP) {
      this(
          model,
          frequencyPenalty,
          maxTokens,
          presencePenalty,
          stopSequences,
          temperature,
          topK,
          topP,
          null,
          null);
    }
  }
}
