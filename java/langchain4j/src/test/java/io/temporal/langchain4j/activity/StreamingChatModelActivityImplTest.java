package io.temporal.langchain4j.activity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.exception.AuthenticationException;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.PartialResponse;
import dev.langchain4j.model.chat.response.PartialResponseContext;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import dev.langchain4j.model.chat.response.StreamingHandle;
import io.temporal.activity.ActivityOptions;
import io.temporal.common.RetryOptions;
import io.temporal.failure.ActivityFailure;
import io.temporal.failure.ApplicationFailure;
import io.temporal.langchain4j.internal.ChatCodec;
import io.temporal.langchain4j.internal.Failures;
import io.temporal.testing.TestActivityEnvironment;
import java.time.Duration;
import java.time.Instant;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.Supplier;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/** Worker-side cancellation and validation of streaming model calls. */
@Timeout(30)
class StreamingChatModelActivityImplTest {

  private static final ActivityOptions OPTIONS =
      ActivityOptions.newBuilder()
          .setStartToCloseTimeout(Duration.ofSeconds(10))
          .setHeartbeatTimeout(Duration.ofMillis(300))
          .setRetryOptions(RetryOptions.newBuilder().setMaximumAttempts(1).build())
          .build();
  // No heartbeats, so only the interruption can cancel the call.
  private static final ActivityOptions NO_HEARTBEATS =
      ActivityOptions.newBuilder(OPTIONS).setHeartbeatTimeout(Duration.ZERO).build();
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

  private StreamingChatModelActivity register(StreamingChatModel model) {
    return register(() -> model);
  }

  private StreamingChatModelActivity register(Supplier<StreamingChatModel> registration) {
    environment.registerActivitiesImplementations(
        new StreamingChatModelActivityImpl(Map.of("model", registration)));
    return environment.newActivityStub(StreamingChatModelActivity.class, OPTIONS);
  }

  private static final class RecordingHandle implements StreamingHandle {
    private final AtomicBoolean cancelled = new AtomicBoolean();

    @Override
    public void cancel() {
      cancelled.set(true);
    }

    @Override
    public boolean isCancelled() {
      return cancelled.get();
    }
  }

  private ApplicationFailure failure(StreamingChatModelActivity activity) {
    ActivityFailure failure =
        assertThrows(
            ActivityFailure.class,
            () -> activity.streamingChat(new StreamingChatInput(REQUEST, null)));
    return (ApplicationFailure) failure.getCause();
  }

  @Test
  void aCancellationCancelsTheProvidersStreamAndReleasesTheActivity() throws Exception {
    AtomicBoolean cancelled = new AtomicBoolean();
    StreamingHandle handle =
        new StreamingHandle() {
          @Override
          public void cancel() {
            cancelled.set(true);
          }

          @Override
          public boolean isCancelled() {
            return cancelled.get();
          }
        };
    StreamingChatModel neverCompletes =
        new StreamingChatModel() {
          @Override
          public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
            handler.onPartialResponse(
                new PartialResponse("Hel"), new PartialResponseContext(handle));
          }
        };
    StreamingChatModelActivity activity = register(neverCompletes);
    environment.requestCancelActivity();

    assertThrows(
        RuntimeException.class,
        () -> activity.streamingChat(new StreamingChatInput(REQUEST, null)));
    awaitTrue(cancelled::get, "the provider's stream is cancelled");
  }

  @Test
  void aBlankTopicIsNotRetried() {
    StreamingChatModelActivity activity =
        register(
            new StreamingChatModel() {
              @Override
              public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                throw new AssertionError("must not be called");
              }
            });
    ActivityFailure failure =
        assertThrows(
            ActivityFailure.class,
            () -> activity.streamingChat(new StreamingChatInput(REQUEST, " ")));
    ApplicationFailure cause = (ApplicationFailure) failure.getCause();
    assertEquals(StreamingChatModelActivityImpl.STREAM_ERROR, cause.getType());
    assertTrue(cause.isNonRetryable());
  }

  @Test
  void aHandleThatArrivesAfterTheCancellationIsCancelled() throws Exception {
    AtomicReference<StreamingChatResponseHandler> late = new AtomicReference<>();
    StreamingChatModelActivity activity =
        register(
            new StreamingChatModel() {
              @Override
              public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                // The provider answers later, on its own thread.
                late.set(handler);
              }
            });
    environment.requestCancelActivity();

    assertThrows(
        RuntimeException.class,
        () -> activity.streamingChat(new StreamingChatInput(REQUEST, null)));
    RecordingHandle handle = new RecordingHandle();
    late.get().onPartialResponse(new PartialResponse("Hel"), new PartialResponseContext(handle));
    awaitTrue(handle::isCancelled, "the late stream is cancelled");
  }

  @Test
  void anApplicationFailureThrownByTheProviderIsSanitized() {
    ApplicationFailure cause =
        failure(
            register(
                new StreamingChatModel() {
                  @Override
                  public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                    throw ApplicationFailure.newNonRetryableFailure(
                        "prompt: secret", "ProviderError", "secret details");
                  }
                }));
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertFalse(cause.getOriginalMessage().contains("secret"));
    assertEquals(0, cause.getDetails().getSize(), "no provider details");
    assertNull(cause.getCause());
  }

  @Test
  void anApplicationFailurePassedToOnErrorIsSanitized() {
    ApplicationFailure cause =
        failure(
            register(
                new StreamingChatModel() {
                  @Override
                  public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                    handler.onError(
                        ApplicationFailure.newFailure("prompt: secret", "ProviderError"));
                  }
                }));
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertFalse(cause.getOriginalMessage().contains("secret"));
    assertNull(cause.getCause());
  }

  @Test
  void anErrorPassedToOnErrorIsSanitized() {
    ApplicationFailure cause =
        failure(
            register(
                new StreamingChatModel() {
                  @Override
                  public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                    handler.onError(new AssertionError("prompt: secret"));
                  }
                }));
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertFalse(cause.getOriginalMessage().contains("secret"), cause.getOriginalMessage());
    assertNull(cause.getCause());
  }

  @Test
  void anErrorThrownByTheProviderIsSanitized() {
    ApplicationFailure cause =
        failure(
            register(
                new StreamingChatModel() {
                  @Override
                  public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                    throw new AssertionError("prompt: secret");
                  }
                }));
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertFalse(cause.getOriginalMessage().contains("secret"), cause.getOriginalMessage());
    assertNull(cause.getCause());
  }

  @Test
  void aFailedModelCreationIsClassifiedAndSanitized() {
    ApplicationFailure cause =
        failure(
            register(
                () -> {
                  throw new AuthenticationException("Invalid API key secret");
                }));
    assertEquals(Failures.MODEL_ERROR, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertFalse(cause.getOriginalMessage().contains("secret"));
  }

  @Test
  void cancellingTheStreamRunsOffTheHeartbeatThreads() throws Exception {
    AtomicReference<String> cancelledOn = new AtomicReference<>();
    CountDownLatch cancelled = new CountDownLatch(1);
    StreamingHandle handle =
        new StreamingHandle() {
          @Override
          public void cancel() {
            cancelledOn.set(Thread.currentThread().getName());
            cancelled.countDown();
          }

          @Override
          public boolean isCancelled() {
            return cancelled.getCount() == 0;
          }
        };
    StreamingChatModelActivity activity =
        register(
            new StreamingChatModel() {
              @Override
              public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                handler.onPartialResponse(
                    new PartialResponse("Hel"), new PartialResponseContext(handle));
              }
            });
    environment.requestCancelActivity();

    assertThrows(
        RuntimeException.class,
        () -> activity.streamingChat(new StreamingChatInput(REQUEST, null)));
    assertTrue(cancelled.await(10, TimeUnit.SECONDS));
    assertFalse(
        cancelledOn.get().startsWith("langchain4j-heartbeat"),
        "a slow provider cancel must not hold up other activities' heartbeats");
  }

  @Test
  void anInterruptedStreamIsCancelled() throws Exception {
    RecordingHandle handle = new RecordingHandle();
    AtomicReference<Thread> activityThread = new AtomicReference<>();
    CountDownLatch streaming = new CountDownLatch(1);
    environment.registerActivitiesImplementations(
        new StreamingChatModelActivityImpl(
            Map.of(
                "model",
                () ->
                    new StreamingChatModel() {
                      @Override
                      public void doChat(
                          ChatRequest request, StreamingChatResponseHandler handler) {
                        activityThread.set(Thread.currentThread());
                        handler.onPartialResponse(
                            new PartialResponse("Hel"), new PartialResponseContext(handle));
                        streaming.countDown();
                      }
                    })));
    StreamingChatModelActivity activity =
        environment.newActivityStub(StreamingChatModelActivity.class, NO_HEARTBEATS);
    Thread caller =
        new Thread(
            () -> {
              try {
                activity.streamingChat(new StreamingChatInput(REQUEST, null));
              } catch (RuntimeException expected) {
                // The interrupted attempt fails.
              }
            });
    caller.start();
    assertTrue(streaming.await(10, TimeUnit.SECONDS));
    // As a worker's shutdownNow() interrupts its activity threads.
    activityThread.get().interrupt();
    caller.join(10_000);
    awaitTrue(handle::isCancelled, "the interrupted stream is cancelled");
  }

  @Test
  void anInterruptedStreamReleasesTheActivityWhileTheCancellationBlocks() throws Exception {
    CountDownLatch release = new CountDownLatch(1);
    AtomicBoolean cancelled = new AtomicBoolean();
    StreamingHandle slowToCancel =
        new StreamingHandle() {
          @Override
          public void cancel() {
            try {
              release.await(10, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
            cancelled.set(true);
          }

          @Override
          public boolean isCancelled() {
            return cancelled.get();
          }
        };
    AtomicReference<Thread> activityThread = new AtomicReference<>();
    CountDownLatch streaming = new CountDownLatch(1);
    environment.registerActivitiesImplementations(
        new StreamingChatModelActivityImpl(
            Map.of(
                "model",
                () ->
                    new StreamingChatModel() {
                      @Override
                      public void doChat(
                          ChatRequest request, StreamingChatResponseHandler handler) {
                        activityThread.set(Thread.currentThread());
                        handler.onPartialResponse(
                            new PartialResponse("Hel"), new PartialResponseContext(slowToCancel));
                        streaming.countDown();
                      }
                    })));
    StreamingChatModelActivity activity =
        environment.newActivityStub(StreamingChatModelActivity.class, NO_HEARTBEATS);
    Thread caller =
        new Thread(
            () -> {
              try {
                activity.streamingChat(new StreamingChatInput(REQUEST, null));
              } catch (RuntimeException expected) {
                // The interrupted attempt fails.
              }
            });
    caller.start();
    assertTrue(streaming.await(10, TimeUnit.SECONDS));
    activityThread.get().interrupt();
    caller.join(5_000);
    assertFalse(caller.isAlive(), "the activity ends although cancelling the stream still blocks");
    release.countDown();
    awaitTrue(slowToCancel::isCancelled, "the stream is still cancelled");
  }

  @Test
  void aCancellationDuringModelCreationDoesNotStartTheStream() {
    AtomicBoolean started = new AtomicBoolean();
    StreamingChatModelActivity activity =
        register(
            () -> {
              // Slow client setup, longer than the heartbeat timeout's ticks.
              sleep(1_000);
              return new StreamingChatModel() {
                @Override
                public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                  started.set(true);
                }
              };
            });
    environment.requestCancelActivity();

    assertThrows(
        RuntimeException.class,
        () -> activity.streamingChat(new StreamingChatInput(REQUEST, null)));
    assertFalse(started.get(), "no stream is started after the cancellation");
  }

  @Test
  void aLateHandleDeliveredDuringTheModelCallIsCancelledOffTheActivityThread() throws Exception {
    CountDownLatch releaseCancel = new CountDownLatch(1);
    AtomicBoolean cancelled = new AtomicBoolean();
    StreamingHandle slowToCancel =
        new StreamingHandle() {
          @Override
          public void cancel() {
            // As a provider that blocks while it stops the stream.
            try {
              releaseCancel.await(10, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
            cancelled.set(true);
          }

          @Override
          public boolean isCancelled() {
            return cancelled.get();
          }
        };
    StreamingChatModelActivity activity =
        register(
            new StreamingChatModel() {
              @Override
              public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                // The heartbeat abandons the attempt before the provider's first callback, which
                // it makes from inside chat(), on the activity thread.
                sleep(1_000);
                handler.onPartialResponse(
                    new PartialResponse("Hel"), new PartialResponseContext(slowToCancel));
              }
            });
    environment.requestCancelActivity();
    Thread caller =
        new Thread(
            () -> {
              try {
                activity.streamingChat(new StreamingChatInput(REQUEST, null));
              } catch (RuntimeException expected) {
                // The cancelled attempt fails.
              }
            });
    caller.start();
    caller.join(5_000);
    assertFalse(caller.isAlive(), "the activity ends although cancelling the stream still blocks");
    releaseCancel.countDown();
    awaitTrue(cancelled::get, "the late stream is still cancelled");
  }

  @Test
  void aResponseAttributeThatCantReachTheWorkflowIsRefusedWithoutRetries() {
    ApplicationFailure cause =
        failure(
            register(
                new StreamingChatModel() {
                  @Override
                  public void doChat(ChatRequest request, StreamingChatResponseHandler handler) {
                    handler.onCompleteResponse(
                        ChatResponse.builder()
                            .aiMessage(
                                AiMessage.builder()
                                    .text("Hi")
                                    .attributes(Map.of("created", Instant.EPOCH))
                                    .build())
                            .build());
                  }
                }));
    assertEquals(ChatCodec.UNSUPPORTED_RESULT, cause.getType());
    assertTrue(cause.isNonRetryable());
    assertTrue(cause.getOriginalMessage().contains("'created'"), cause.getOriginalMessage());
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
