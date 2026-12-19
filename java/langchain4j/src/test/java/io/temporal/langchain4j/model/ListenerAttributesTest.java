package io.temporal.langchain4j.model;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.ChatRequestOptions;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import org.junit.jupiter.api.Test;

/** Listener attributes can't cross the Activity boundary, so both adapters refuse them. */
class ListenerAttributesTest {

  private static final ChatRequest REQUEST =
      ChatRequest.builder().messages(UserMessage.from("Hi")).build();
  private static final ChatRequestOptions WITH_ATTRIBUTES =
      ChatRequestOptions.builder().addListenerAttribute("traceId", "abc").build();

  @Test
  void theChatModelRefusesListenerAttributes() {
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> TemporalChatModel.create("openai").chat(REQUEST, WITH_ATTRIBUTES));
    assertTrue(error.getMessage().contains("Listener attributes"));
  }

  @Test
  void theStreamingChatModelRefusesListenerAttributes() {
    StreamingChatResponseHandler handler =
        new StreamingChatResponseHandler() {
          @Override
          public void onCompleteResponse(ChatResponse completeResponse) {}

          @Override
          public void onError(Throwable error) {}
        };
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () ->
                TemporalStreamingChatModel.create("openai")
                    .chat(REQUEST, WITH_ATTRIBUTES, handler));
    assertTrue(error.getMessage().contains("Listener attributes"));
  }
}
