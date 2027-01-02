package io.temporal.springai.util;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import io.temporal.activity.ActivityExecutionContext;
import io.temporal.activity.ActivityInfo;
import io.temporal.client.ActivityCanceledException;
import io.temporal.client.ActivityWorkerShutdownException;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

class ActivityHeartbeatsTest {

  @Test
  void runsTheCallWithNoHeartbeatsOutsideAnActivity() {
    Thread caller = Thread.currentThread();

    assertSame(caller, ActivityHeartbeats.run(Thread::currentThread));
  }

  @Test
  void sendsNoHeartbeatsWithoutAHeartbeatTimeout() {
    FakeContext context = new FakeContext(null);

    assertEquals("done", ActivityHeartbeats.run(context.mock, () -> sleepThen(300, "done")));
    assertEquals(0, context.beats.get());
  }

  @Test
  void sendsNoHeartbeatsWithAZeroHeartbeatTimeout() {
    FakeContext context = new FakeContext(Duration.ZERO);

    assertEquals("done", ActivityHeartbeats.run(context.mock, () -> sleepThen(300, "done")));
    assertEquals(0, context.beats.get());
  }

  @Test
  void runsTheCallOnTheCallingThread() {
    FakeContext context = new FakeContext(Duration.ofMillis(200));
    Thread caller = Thread.currentThread();

    assertSame(caller, ActivityHeartbeats.run(context.mock, Thread::currentThread));
  }

  @Test
  void sendsNoHeartbeatForACallShorterThanHalfTheTimeout() throws InterruptedException {
    FakeContext context = new FakeContext(Duration.ofSeconds(2));

    assertEquals("done", ActivityHeartbeats.run(context.mock, () -> sleepThen(100, "done")));
    Thread.sleep(1_200);
    assertEquals(0, context.beats.get(), "the timer stops when the call returns");
  }

  @Test
  void heartbeatsEveryHalfTimeoutFromHalfTheTimeoutIntoTheCall() {
    FakeContext context = new FakeContext(Duration.ofMillis(400));
    long start = System.nanoTime();

    assertEquals("done", ActivityHeartbeats.run(context.mock, () -> sleepThen(1_100, "done")));

    assertTrue(context.beats.get() >= 3, "beats: " + context.beats.get());
    long firstMillis = (context.times.get(0) - start) / 1_000_000;
    assertTrue(firstMillis >= 190, "first beat came " + firstMillis + " ms into the call");
  }

  @Test
  void failsWithTheCancellationOnceTheCallReturns() throws InterruptedException {
    FakeContext context = new FakeContext(Duration.ofMillis(100));
    ActivityCanceledException cancel = new ActivityCanceledException();
    context.failWith = cancel;

    ActivityCanceledException thrown =
        assertThrows(
            ActivityCanceledException.class,
            () -> ActivityHeartbeats.run(context.mock, () -> sleepThen(400, "dropped")));

    assertSame(cancel, thrown);
    Thread.sleep(300);
    assertEquals(1, context.beats.get(), "no heartbeat after the cancellation");
  }

  @Test
  void reportsTheCancellationWhenTheCallFailsAfterIt() {
    FakeContext context = new FakeContext(Duration.ofMillis(100));
    context.failWith = new ActivityCanceledException();
    IllegalStateException failure = new IllegalStateException("provider closed the stream");

    ActivityCanceledException cancel = (ActivityCanceledException) context.failWith;

    assertSame(
        cancel,
        assertThrows(
            ActivityCanceledException.class,
            () ->
                ActivityHeartbeats.run(
                    context.mock,
                    () -> {
                      sleepThen(300, null);
                      throw failure;
                    })));
  }

  @Test
  void rethrowsTheCallFailureWhenNothingWasReported() {
    FakeContext context = new FakeContext(Duration.ofMillis(100));
    IllegalStateException failure = new IllegalStateException("bad request");

    assertSame(
        failure,
        assertThrows(
            IllegalStateException.class,
            () ->
                ActivityHeartbeats.run(
                    context.mock,
                    () -> {
                      throw failure;
                    })));
  }

  @Test
  void returnsTheResultWhenTheWorkerShutsDownDuringTheCall() {
    FakeContext context = new FakeContext(Duration.ofMillis(100));
    context.failWith = new ActivityWorkerShutdownException();

    assertEquals("done", ActivityHeartbeats.run(context.mock, () -> sleepThen(300, "done")));
  }

  @Test
  void keepsHeartbeatingAfterAFailedHeartbeat() {
    FakeContext context = new FakeContext(Duration.ofMillis(100));
    context.failOnce = new RuntimeException("server unavailable");

    assertEquals("done", ActivityHeartbeats.run(context.mock, () -> sleepThen(500, "done")));
    assertTrue(context.beats.get() >= 3, "beats: " + context.beats.get());
  }

  private static <T> T sleepThen(long millis, T value) {
    try {
      Thread.sleep(millis);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IllegalStateException(e);
    }
    return value;
  }

  /** An activity context that counts heartbeats and can fail them. */
  private static final class FakeContext {
    final ActivityExecutionContext mock = mock(ActivityExecutionContext.class);
    final AtomicInteger beats = new AtomicInteger();
    final List<Long> times = new CopyOnWriteArrayList<>();
    volatile RuntimeException failWith;
    volatile RuntimeException failOnce;

    FakeContext(Duration heartbeatTimeout) {
      ActivityInfo info = mock(ActivityInfo.class);
      when(info.getHeartbeatTimeout()).thenReturn(heartbeatTimeout);
      when(mock.getInfo()).thenReturn(info);
      doAnswer(
              invocation -> {
                beats.incrementAndGet();
                times.add(System.nanoTime());
                RuntimeException once = failOnce;
                if (once != null) {
                  failOnce = null;
                  throw once;
                }
                if (failWith != null) {
                  throw failWith;
                }
                return null;
              })
          .when(mock)
          .heartbeat(any());
    }
  }
}
