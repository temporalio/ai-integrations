package io.temporal.langchain4j.internal;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Runs provider cancellations on their own threads. Cancelling a stream or an MCP call can block,
 * for example on a cancellation notification to the server, so it must not hold up a heartbeat
 * thread that other activities share, or an activity thread that a worker shutdown waits for.
 */
public final class Cancellations {

  private static final Logger log = LoggerFactory.getLogger(Cancellations.class);
  private static final ExecutorService EXECUTOR =
      Executors.newCachedThreadPool(
          runnable -> {
            Thread thread = new Thread(runnable, "langchain4j-cancellation");
            thread.setDaemon(true);
            return thread;
          });

  private Cancellations() {}

  /** Runs the cancellation on a cancellation thread; a failure is logged. */
  public static void dispatch(Runnable cancellation) {
    EXECUTOR.execute(
        () -> {
          try {
            cancellation.run();
          } catch (RuntimeException e) {
            log.debug("Cancelling the call failed", e);
          }
        });
  }
}
