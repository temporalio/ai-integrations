package io.temporal.langchain4j.activity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.langchain4j.data.image.Image;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.exception.AuthenticationException;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import io.temporal.activity.ActivityOptions;
import io.temporal.common.RetryOptions;
import io.temporal.failure.ActivityFailure;
import io.temporal.failure.ApplicationFailure;
import io.temporal.langchain4j.internal.ChatCodec;
import io.temporal.langchain4j.internal.Failures;
import io.temporal.testing.TestActivityEnvironment;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/** Worker-side failure handling of chat model calls. */
@Timeout(30)
class ChatModelActivityImplTest {

  private static final ActivityOptions OPTIONS =
      ActivityOptions.newBuilder()
          .setStartToCloseTimeout(Duration.ofSeconds(10))
          .setRetryOptions(
              RetryOptions.newBuilder()
                  .setMaximumAttempts(3)
                  .setInitialInterval(Duration.ofMillis(1))
                  .build())
          .build();
  private static final ChatInput REQUEST =
      ChatCodec.encode("model", ChatRequest.builder().messages(UserMessage.from("Hi")).build());

  private TestActivityEnvironment environment;

  @BeforeEach
  void setUp() {
    environment = TestActivityEnvironment.newInstance();
  }

  @AfterEach
  void tearDown() {
    environment.close();
  }

  private ApplicationFailure failure(Supplier<ChatModel> registration) {
    environment.registerActivitiesImplementations(
        new ChatModelActivityImpl(Map.of("model", registration)));
    ChatModelActivity activity = environment.newActivityStub(ChatModelActivity.class, OPTIONS);
    ActivityFailure failure = assertThrows(ActivityFailure.class, () -> activity.chat(REQUEST));
    return (ApplicationFailure) failure.getCause();
  }

  @Test
  void aFinalErrorFromModelCreationIsNotRetriedAndStaysOutOfTheHistory() {
    AtomicInteger creations = new AtomicInteger();
    ApplicationFailure cause =
        failure(
            () -> {
              creations.incrementAndGet();
              throw new AuthenticationException("Invalid API key secret");
            });
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertEquals(1, creations.get());
    assertFalse(cause.getOriginalMessage().contains("secret"));
    assertNull(cause.getCause());
  }

  @Test
  void anErrorThrownByTheModelIsSanitized() {
    ChatModel model =
        new ChatModel() {
          @Override
          public ChatResponse doChat(ChatRequest request) {
            throw new AssertionError("prompt: secret");
          }
        };
    ApplicationFailure cause = failure(() -> model);
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertFalse(cause.getOriginalMessage().contains("secret"), cause.getOriginalMessage());
    assertNull(cause.getCause());
  }

  @Test
  void aNonRetryableApplicationFailureFromTheModelStaysNonRetryable() {
    ChatModel model =
        new ChatModel() {
          @Override
          public ChatResponse doChat(ChatRequest request) {
            throw ApplicationFailure.newNonRetryableFailure("prompt: secret", "ProviderError");
          }
        };
    ApplicationFailure cause = failure(() -> model);
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertFalse(cause.getOriginalMessage().contains("secret"));
  }

  @Test
  void aCancellationDuringModelCreationDoesNotSendTheRequest() {
    AtomicInteger requests = new AtomicInteger();
    environment.registerActivitiesImplementations(
        new ChatModelActivityImpl(
            Map.of(
                "model",
                () -> {
                  // Slow client setup, longer than the heartbeat timeout's ticks.
                  try {
                    Thread.sleep(1_000);
                  } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                  }
                  return new ChatModel() {
                    @Override
                    public ChatResponse doChat(ChatRequest request) {
                      requests.incrementAndGet();
                      return ChatResponse.builder().aiMessage(AiMessage.from("Hi")).build();
                    }
                  };
                })));
    ChatModelActivity activity =
        environment.newActivityStub(
            ChatModelActivity.class,
            ActivityOptions.newBuilder(OPTIONS)
                .setHeartbeatTimeout(Duration.ofMillis(300))
                .setRetryOptions(RetryOptions.newBuilder().setMaximumAttempts(1).build())
                .build());
    environment.requestCancelActivity();

    assertThrows(RuntimeException.class, () -> activity.chat(REQUEST));
    assertEquals(0, requests.get(), "no request is sent after the cancellation");
  }

  @Test
  void generatedImagesReachTheWorkflowAsImages() {
    Image image = Image.builder().base64Data("iVBORw0KGgo=").mimeType("image/png").build();
    environment.registerActivitiesImplementations(
        new ChatModelActivityImpl(
            Map.of(
                "model",
                () ->
                    new ChatModel() {
                      @Override
                      public ChatResponse doChat(ChatRequest request) {
                        return ChatResponse.builder()
                            .aiMessage(
                                AiMessage.builder()
                                    .text("A fox")
                                    .attributes(
                                        Map.of(AiMessage.GENERATED_IMAGES_KEY, List.of(image)))
                                    .build())
                            .build();
                      }
                    })));
    ChatModelActivity activity = environment.newActivityStub(ChatModelActivity.class, OPTIONS);

    AiMessage message = ChatCodec.decode(activity.chat(REQUEST)).aiMessage();
    assertEquals(List.of(image), message.images());
  }

  @Test
  void aResponseAttributeThatCantReachTheWorkflowIsRefusedWithoutRetries() {
    AtomicInteger calls = new AtomicInteger();
    ApplicationFailure failure =
        failure(
            () ->
                new ChatModel() {
                  @Override
                  public ChatResponse doChat(ChatRequest request) {
                    calls.incrementAndGet();
                    return ChatResponse.builder()
                        .aiMessage(
                            AiMessage.builder()
                                .text("Hi")
                                .attributes(Map.of("created", Instant.EPOCH))
                                .build())
                        .build();
                  }
                });
    assertEquals(ChatCodec.UNSUPPORTED_RESULT, failure.getType());
    assertTrue(failure.isNonRetryable());
    assertTrue(failure.getOriginalMessage().contains("'created'"), failure.getOriginalMessage());
    assertEquals(1, calls.get(), "the same response type would fail again, so it isn't retried");
  }
}
