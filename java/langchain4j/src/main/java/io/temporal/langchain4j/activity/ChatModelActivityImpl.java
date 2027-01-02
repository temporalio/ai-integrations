package io.temporal.langchain4j.activity;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.response.ChatResponse;
import io.temporal.activity.Activity;
import io.temporal.client.ActivityCompletionException;
import io.temporal.failure.ApplicationFailure;
import io.temporal.langchain4j.internal.ChatCodec;
import io.temporal.langchain4j.internal.Failures;
import io.temporal.langchain4j.internal.Heartbeats;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Runs chat requests against the chat models registered with {@code LangChain4jPlugin}. */
public final class ChatModelActivityImpl implements ChatModelActivity {

  /** The failure type when a workflow names a model that the worker doesn't serve. */
  public static final String UNKNOWN_MODEL = "LangChain4jUnknownModel";

  private static final Logger log = LoggerFactory.getLogger(ChatModelActivityImpl.class);

  private final Map<String, Supplier<ChatModel>> registrations;
  private final Map<String, ChatModel> models = new ConcurrentHashMap<>();

  /** Creates the activity for the given registrations; each model is created on first use. */
  public ChatModelActivityImpl(Map<String, Supplier<ChatModel>> registrations) {
    this.registrations = Map.copyOf(Objects.requireNonNull(registrations, "registrations"));
  }

  @Override
  public ChatOutput chat(ChatInput input) {
    Supplier<ChatModel> registration = registration(input.model());
    ChatResponse response;
    try (Heartbeats heartbeats = Heartbeats.start(Activity.getExecutionContext())) {
      // Creating the model runs under the heartbeats and the failure handling of the call.
      ChatModel model =
          models.computeIfAbsent(
              input.model(), key -> Objects.requireNonNull(registration.get(), key));
      ActivityCompletionException completion = heartbeats.completion();
      if (completion != null) {
        // Cancelled while the model was being created: don't send the request.
        throw completion;
      }
      response = model.chat(ChatCodec.decode(input));
    } catch (ActivityCompletionException e) {
      throw e;
    } catch (RuntimeException e) {
      throw Failures.modelFailure(input.model(), e);
    } catch (VirtualMachineError e) {
      throw e;
    } catch (Error e) {
      // Sanitized like an exception: the SDK would record the error's message and causes.
      throw Failures.modelFailure(input.model(), e);
    }
    try {
      return ChatCodec.encode(response);
    } catch (ChatCodec.UnsupportedValueException e) {
      throw unsupportedResult(input.model(), e);
    }
  }

  /**
   * Refuses, without retries, a response holding a value that can't reach the workflow unchanged.
   * The message names only the attribute and its type, so the response stays out of the history.
   */
  static ApplicationFailure unsupportedResult(String model, ChatCodec.UnsupportedValueException e) {
    log.warn("Chat model {} returned a response that can't be sent to the workflow", model, e);
    return ApplicationFailure.newNonRetryableFailure(
        "Chat model "
            + model
            + " returned a response that can't be sent to the workflow: "
            + e.getMessage(),
        ChatCodec.UNSUPPORTED_RESULT);
  }

  private Supplier<ChatModel> registration(String name) {
    Supplier<ChatModel> registration = registrations.get(name);
    if (registration == null) {
      throw ApplicationFailure.newNonRetryableFailure(
          "No chat model is registered under '"
              + name
              + "'. Register it with LangChain4jPlugin.newBuilder().chatModel(...); registered: "
              + registrations.keySet(),
          UNKNOWN_MODEL);
    }
    return registration;
  }
}
