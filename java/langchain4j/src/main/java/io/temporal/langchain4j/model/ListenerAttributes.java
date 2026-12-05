package io.temporal.langchain4j.model;

import dev.langchain4j.model.chat.ChatRequestOptions;

/** Refuses chat listener attributes, which can't cross the Activity boundary. */
final class ListenerAttributes {

  private ListenerAttributes() {}

  static void refuse(String model, ChatRequestOptions options) {
    if (options != null && !options.listenerAttributes().isEmpty()) {
      throw new IllegalArgumentException(
          "Listener attributes are not supported by the Temporal chat model '"
              + model
              + "': the registered model and its listeners run on the worker. Set listeners and"
              + " their attributes on the model registered with LangChain4jPlugin instead");
    }
  }
}
