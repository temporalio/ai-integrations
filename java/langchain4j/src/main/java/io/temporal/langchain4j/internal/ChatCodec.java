package io.temporal.langchain4j.internal;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.data.audio.Audio;
import dev.langchain4j.data.image.Image;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.ChatMessageDeserializer;
import dev.langchain4j.data.message.ChatMessageSerializer;
import dev.langchain4j.data.message.CustomMessage;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.ToolExecutionResultMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.internal.JsonSchemaElementJsonUtils;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.request.ChatRequestParameters;
import dev.langchain4j.model.chat.request.DefaultChatRequestParameters;
import dev.langchain4j.model.chat.request.ResponseFormat;
import dev.langchain4j.model.chat.request.ResponseFormatType;
import dev.langchain4j.model.chat.request.ToolChoice;
import dev.langchain4j.model.chat.request.json.JsonSchema;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.ChatResponseMetadata;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.TokenUsage;
import io.temporal.langchain4j.activity.ChatInput;
import io.temporal.langchain4j.activity.ChatOutput;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import javax.annotation.Nullable;

/**
 * Converts LangChain4j chat requests and responses to and from the activity's input and output.
 * Messages and tool specifications use LangChain4j's own JSON forms, so every content type they
 * support, such as images and tool execution requests, crosses the activity boundary unchanged.
 * Message attributes are untyped in that form: the images and audio a model generated are given
 * their types back, and any other attribute that JSON would change is refused. Tool specifications
 * go through {@link ToolSpecificationCodec}, which does the same for their metadata.
 */
public final class ChatCodec {

  /** The failure type when a model's response holds a value that can't reach the workflow. */
  public static final String UNSUPPORTED_RESULT = "LangChain4jUnsupportedResult";

  /** A message holds a value that JSON, and so the payload converter, would change. */
  public static final class UnsupportedValueException extends IllegalArgumentException {
    UnsupportedValueException(String message, @Nullable Throwable cause) {
      super(message, cause);
    }
  }

  private ChatCodec() {}

  /**
   * Encodes a request for the activity.
   *
   * @throws IllegalArgumentException if the request carries provider-specific parameters, which
   *     only the provider's own model understands, or a message attribute or tool metadata value
   *     that JSON would change
   */
  public static ChatInput encode(String model, ChatRequest request) {
    request.messages().forEach(ChatCodec::checkRoundTrip);
    return new ChatInput(
        model,
        ChatMessageSerializer.messagesToJson(request.messages()),
        encode(request.parameters()));
  }

  /** Decodes the activity input back into the request it was encoded from. */
  public static ChatRequest decode(ChatInput input) {
    List<ChatMessage> messages = new ArrayList<>();
    for (ChatMessage message : ChatMessageDeserializer.messagesFromJson(input.messages())) {
      messages.add(typed(message));
    }
    ChatRequest.Builder request = ChatRequest.builder().messages(messages);
    ChatInput.Parameters parameters = input.parameters();
    if (parameters != null) {
      request.parameters(decode(parameters));
    }
    return request.build();
  }

  /**
   * Encodes a response as the activity result.
   *
   * @throws UnsupportedValueException if the message holds an attribute that JSON would change
   */
  public static ChatOutput encode(ChatResponse response) {
    checkRoundTrip(response.aiMessage());
    ChatResponseMetadata metadata = response.metadata();
    TokenUsage usage = metadata == null ? null : metadata.tokenUsage();
    FinishReason finishReason = metadata == null ? null : metadata.finishReason();
    return new ChatOutput(
        ChatMessageSerializer.messageToJson(response.aiMessage()),
        metadata == null ? null : metadata.id(),
        metadata == null ? null : metadata.modelName(),
        usage == null ? null : usage.inputTokenCount(),
        usage == null ? null : usage.outputTokenCount(),
        usage == null ? null : usage.totalTokenCount(),
        finishReason == null ? null : finishReason.name());
  }

  /** Decodes the activity result back into a response. */
  public static ChatResponse decode(ChatOutput output) {
    ChatResponse.Builder response =
        ChatResponse.builder()
            .aiMessage(
                (AiMessage) typed(ChatMessageDeserializer.messageFromJson(output.aiMessage())))
            .id(output.id())
            .modelName(output.modelName());
    if (output.inputTokenCount() != null
        || output.outputTokenCount() != null
        || output.totalTokenCount() != null) {
      response.tokenUsage(
          new TokenUsage(
              output.inputTokenCount(), output.outputTokenCount(), output.totalTokenCount()));
    }
    if (output.finishReason() != null) {
      response.finishReason(FinishReason.valueOf(output.finishReason()));
    }
    return response.build();
  }

  @Nullable
  private static ChatInput.Parameters encode(@Nullable ChatRequestParameters parameters) {
    if (parameters == null) {
      return null;
    }
    if (parameters.getClass() != DefaultChatRequestParameters.class) {
      throw new IllegalArgumentException(
          "Provider-specific chat request parameters ("
              + parameters.getClass().getName()
              + ") are not supported by TemporalChatModel: only the provider's own model"
              + " understands them, and it runs on the worker. Set them on the ChatModel"
              + " registered with LangChain4jPlugin instead.");
    }
    List<ToolSpecification> tools = parameters.toolSpecifications();
    ResponseFormat format = parameters.responseFormat();
    ToolChoice toolChoice = parameters.toolChoice();
    return new ChatInput.Parameters(
        parameters.modelName(),
        parameters.temperature(),
        parameters.topP(),
        parameters.topK(),
        parameters.frequencyPenalty(),
        parameters.presencePenalty(),
        parameters.maxOutputTokens(),
        nullIfEmpty(parameters.stopSequences()),
        tools == null || tools.isEmpty()
            ? null
            : tools.stream().map(ToolSpecificationCodec::encode).toList(),
        toolChoice == null ? null : toolChoice.name(),
        format == null ? null : encode(format));
  }

  private static ChatInput.ResponseFormat encode(ResponseFormat format) {
    JsonSchema schema = format.jsonSchema();
    return new ChatInput.ResponseFormat(
        format.type().name(),
        schema == null ? null : schema.name(),
        schema == null || schema.rootElement() == null
            ? null
            : JsonSchemaElementJsonUtils.toMap(schema.rootElement()));
  }

  private static ChatRequestParameters decode(ChatInput.Parameters parameters) {
    DefaultChatRequestParameters.Builder<?> builder =
        DefaultChatRequestParameters.builder()
            .modelName(parameters.modelName())
            .temperature(parameters.temperature())
            .topP(parameters.topP())
            .topK(parameters.topK())
            .frequencyPenalty(parameters.frequencyPenalty())
            .presencePenalty(parameters.presencePenalty())
            .maxOutputTokens(parameters.maxOutputTokens())
            .stopSequences(parameters.stopSequences());
    if (parameters.toolSpecifications() != null) {
      builder.toolSpecifications(
          parameters.toolSpecifications().stream().map(ToolSpecificationCodec::decode).toList());
    }
    if (parameters.toolChoice() != null) {
      builder.toolChoice(ToolChoice.valueOf(parameters.toolChoice()));
    }
    ChatInput.ResponseFormat format = parameters.responseFormat();
    if (format != null) {
      ResponseFormat.Builder responseFormat =
          ResponseFormat.builder().type(ResponseFormatType.valueOf(format.type()));
      if (format.schemaName() != null || format.schema() != null) {
        responseFormat.jsonSchema(
            JsonSchema.builder()
                .name(format.schemaName())
                .rootElement(
                    format.schema() == null
                        ? null
                        : JsonSchemaElementJsonUtils.fromMap(format.schema()))
                .build());
      }
      builder.responseFormat(responseFormat.build());
    }
    return builder.build();
  }

  @Nullable
  private static <T> List<T> nullIfEmpty(@Nullable List<T> list) {
    return list == null || list.isEmpty() ? null : list;
  }

  /**
   * Refuses a message that wouldn't come back equal from its JSON form, naming the attribute that
   * changes, so it fails where it is sent instead of as a ClassCastException where it is read.
   */
  private static void checkRoundTrip(ChatMessage message) {
    ChatMessage back;
    try {
      back =
          typed(
              ChatMessageDeserializer.messageFromJson(
                  ChatMessageSerializer.messageToJson(message)));
    } catch (RuntimeException e) {
      throw unsupported(message, null, e);
    }
    if (!message.equals(back)) {
      throw unsupported(message, back, null);
    }
  }

  private static UnsupportedValueException unsupported(
      ChatMessage message, @Nullable ChatMessage back, @Nullable RuntimeException cause) {
    Map<String, Object> attributes = attributes(message);
    Map<String, Object> returned = back == null ? Map.of() : attributes(back);
    for (Map.Entry<String, Object> attribute : attributes.entrySet()) {
      Object value = attribute.getValue();
      boolean changed =
          back == null ? !isJson(value) : !Objects.equals(value, returned.get(attribute.getKey()));
      if (changed) {
        return new UnsupportedValueException(
            "Attribute '"
                + attribute.getKey()
                + "' of a "
                + message.type()
                + " message holds a "
                + (value == null ? "null" : value.getClass().getTypeName())
                + ", which can't cross the activity boundary unchanged; keep message attributes to"
                + " JSON values (strings, numbers, booleans, lists and maps)",
            cause);
      }
    }
    return new UnsupportedValueException(
        "A " + message.type() + " message can't cross the activity boundary unchanged", cause);
  }

  static boolean isJson(@Nullable Object value) {
    if (value == null || value instanceof String || value instanceof Boolean) {
      return true;
    }
    if (value instanceof Integer || value instanceof Double) {
      return true;
    }
    if (value instanceof List<?> list) {
      return list.stream().allMatch(ChatCodec::isJson);
    }
    if (value instanceof Map<?, ?> map) {
      return map.keySet().stream().allMatch(String.class::isInstance)
          && map.values().stream().allMatch(ChatCodec::isJson);
    }
    return false;
  }

  private static Map<String, Object> attributes(ChatMessage message) {
    Map<String, Object> attributes;
    if (message instanceof AiMessage ai) {
      attributes = ai.attributes();
    } else if (message instanceof UserMessage user) {
      attributes = user.attributes();
    } else if (message instanceof SystemMessage system) {
      attributes = system.attributes();
    } else if (message instanceof ToolExecutionResultMessage result) {
      attributes = result.attributes();
    } else if (message instanceof CustomMessage custom) {
      attributes = custom.attributes();
    } else {
      attributes = null;
    }
    return attributes == null ? Map.of() : attributes;
  }

  /**
   * Gives the images and audio a model generated their types back: an AiMessage keeps them as
   * untyped attributes, which JSON reads back as maps, while {@link AiMessage#images()} and {@link
   * AiMessage#audios()} return them as {@link Image} and {@link Audio}.
   */
  private static ChatMessage typed(ChatMessage message) {
    if (!(message instanceof AiMessage ai)) {
      return message;
    }
    Map<String, Object> attributes = ai.attributes();
    Object images = attributes.get(AiMessage.GENERATED_IMAGES_KEY);
    Object audio = attributes.get(AiMessage.GENERATED_AUDIO_KEY);
    if (!(images instanceof List<?>) && !(audio instanceof List<?>)) {
      return message;
    }
    Map<String, Object> typed = new LinkedHashMap<>(attributes);
    if (images instanceof List<?> list) {
      typed.put(AiMessage.GENERATED_IMAGES_KEY, list.stream().map(ChatCodec::image).toList());
    }
    if (audio instanceof List<?> list) {
      typed.put(AiMessage.GENERATED_AUDIO_KEY, list.stream().map(ChatCodec::audio).toList());
    }
    return ai.toBuilder().attributes(typed).build();
  }

  private static Object image(Object value) {
    if (!(value instanceof Map<?, ?> fields)) {
      return value;
    }
    Image.Builder image = Image.builder();
    if (fields.get("url") instanceof String url) {
      image.url(url);
    }
    return image
        .base64Data((String) fields.get("base64Data"))
        .mimeType((String) fields.get("mimeType"))
        .revisedPrompt((String) fields.get("revisedPrompt"))
        .build();
  }

  private static Object audio(Object value) {
    if (!(value instanceof Map<?, ?> fields)) {
      return value;
    }
    Audio.Builder audio = Audio.builder();
    if (fields.get("url") instanceof String url) {
      audio.url(url);
    }
    if (fields.get("binaryData") instanceof String binary) {
      audio.binaryData(Base64.getDecoder().decode(binary));
    }
    return audio
        .base64Data((String) fields.get("base64Data"))
        .mimeType((String) fields.get("mimeType"))
        .build();
  }
}
