package io.temporal.springai.util;

import io.temporal.activity.Activity;
import io.temporal.activity.ActivityExecutionContext;
import io.temporal.client.ActivityCompletionException;
import io.temporal.client.ActivityWorkerShutdownException;
import java.time.Duration;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;
import javax.annotation.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Heartbeats the current Activity on a timer while a model, tool, embedding or vector store call
 * runs. Internal to the plugin's Activities.
 *
 * <p>When the Activity has a heartbeat timeout, the first heartbeat goes out half the timeout into
 * the call and the next ones every half timeout after that, so a call shorter than half the timeout
 * sends none. Without a heartbeat timeout, or with a zero one, the call runs with no heartbeats.
 *
 * <p>The call itself runs on the Activity thread, as it does without heartbeats, so thread-bound
 * state such as Micrometer observations and the context class loader is unchanged. Spring AI's
 * blocking calls take no cancellation handle, so a cancel can't stop a call that is running: once a
 * heartbeat reports that the Activity was cancelled or timed out, the timer stops, and when the
 * call returns the Activity fails with that cancellation instead of returning the result.
 */
public final class ActivityHeartbeats {

  private static final Logger log = LoggerFactory.getLogger(ActivityHeartbeats.class);

  // A heartbeat may block on an RPC, so a second thread keeps one slow beat from delaying others.
  private static final ScheduledExecutorService EXECUTOR =
      Executors.newScheduledThreadPool(
          2,
          runnable -> {
            Thread thread = new Thread(runnable, "temporal-spring-ai-heartbeat");
            thread.setDaemon(true);
            return thread;
          });

  private ActivityHeartbeats() {}

  /**
   * Runs {@code call} on the calling thread, heartbeating the current Activity while it runs. Runs
   * it with no heartbeats when the caller is not an Activity.
   *
   * @throws ActivityCompletionException when the server reported the Activity as cancelled or timed
   *     out during the call
   */
  public static <T> T run(Supplier<T> call) {
    return run(currentContext(), call);
  }

  /** Like {@link #run(Supplier)}, for an Activity method that returns nothing. */
  public static void run(Runnable call) {
    run(
        () -> {
          call.run();
          return null;
        });
  }

  static <T> T run(@Nullable ActivityExecutionContext context, Supplier<T> call) {
    Duration timeout = context == null ? null : context.getInfo().getHeartbeatTimeout();
    if (timeout == null || timeout.isZero() || timeout.isNegative()) {
      return call.get();
    }
    long periodMillis = Math.max(1, timeout.toMillis() / 2);
    AtomicReference<ActivityCompletionException> completion = new AtomicReference<>();
    ScheduledFuture<?> ticks =
        EXECUTOR.scheduleAtFixedRate(
            () -> {
              try {
                context.heartbeat(null);
              } catch (ActivityCompletionException e) {
                completion.compareAndSet(null, e);
                // Throwing from a periodic task stops its later runs.
                throw e;
              } catch (RuntimeException e) {
                // A failed heartbeat is retried at the next tick; the call itself is unaffected.
                log.debug("Activity heartbeat failed", e);
              }
            },
            periodMillis,
            periodMillis,
            TimeUnit.MILLISECONDS);
    T result;
    try {
      result = call.get();
    } catch (RuntimeException | Error e) {
      ActivityCompletionException reported = completion.get();
      if (reported != null && !(reported instanceof ActivityWorkerShutdownException)) {
        // Temporal's completion exceptions take no suppressed exceptions, so log the failure.
        log.debug("A call failed after its activity was cancelled or timed out", e);
        throw reported;
      }
      throw e;
    } finally {
      ticks.cancel(false);
    }
    ActivityCompletionException reported = completion.get();
    // During a graceful shutdown the Worker can still report a finished call's result.
    if (reported != null && !(reported instanceof ActivityWorkerShutdownException)) {
      throw reported;
    }
    return result;
  }

  @Nullable
  private static ActivityExecutionContext currentContext() {
    try {
      return Activity.getExecutionContext();
    } catch (IllegalStateException e) {
      // Called directly, outside an Activity, for example from a unit test.
      return null;
    }
  }
}
