package io.temporal.langchain4j.internal;

import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.agent.tool.SearchBehavior;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.mcp.client.McpIcon;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import javax.annotation.Nullable;

/**
 * Converts tool specifications to and from LangChain4j's JSON form for the activity boundary.
 * Metadata is untyped in that form: the metadata LangChain4j itself declares with a non-JSON type,
 * a tool's {@link SearchBehavior} and, from its MCP client, the {@code x-mcp-header} mappings and
 * the tool's icons, is given its type back, and any other metadata value that JSON would change is
 * refused. Only values that had that type when encoded are typed again: the encoder names them
 * under {@link #TYPED}, so plain JSON under the same keys comes back as it was.
 */
public final class ToolSpecificationCodec {

  private static final String SEARCH_BEHAVIOR = ToolSpecification.METADATA_SEARCH_BEHAVIOR;

  /** {@code McpToolMetadataKeys.MCP_PARAM_HEADERS}: property path to header name. */
  static final String MCP_PARAM_HEADERS = "mcp-param-headers";

  /** {@code McpToolMetadataKeys.ICONS}: a list of {@code McpIcon}. */
  static final String ICONS = "icons";

  /**
   * Lists the metadata keys whose values the encoder wrote from a non-JSON type; removed again by
   * the decoder.
   */
  static final String TYPED = "io.temporal.langchain4j.typed-metadata";

  private static final String MCP_ICON = "dev.langchain4j.mcp.client.McpIcon";

  private static final String PATH = "path";
  private static final String HEADER = "header";

  private ToolSpecificationCodec() {}

  /**
   * Encodes a tool specification.
   *
   * @throws ChatCodec.UnsupportedValueException if its metadata holds a value that wouldn't come
   *     back unchanged
   */
  public static String encode(ToolSpecification spec) {
    Map<String, Object> metadata = spec.metadata();
    if (metadata != null && metadata.containsKey(TYPED)) {
      throw new ChatCodec.UnsupportedValueException(
          "Metadata key '" + TYPED + "' of tool '" + spec.name() + "' is reserved", null);
    }
    String json;
    try {
      json = withMetadata(spec, jsonSafe(metadata)).toJson();
    } catch (RuntimeException e) {
      throw unsupported(spec, firstNonJson(metadata), e);
    }
    ToolSpecification back;
    try {
      back = decode(json);
    } catch (RuntimeException e) {
      throw unsupported(spec, firstNonJson(metadata), e);
    }
    if (!spec.equals(back)) {
      Map<String, Object> returned = back.metadata() == null ? Map.of() : back.metadata();
      String changed = null;
      if (metadata != null) {
        for (Map.Entry<String, Object> entry : metadata.entrySet()) {
          if (!Objects.equals(entry.getValue(), returned.get(entry.getKey()))) {
            changed = entry.getKey();
            break;
          }
        }
      }
      throw unsupported(spec, changed, null);
    }
    return json;
  }

  /** Decodes a tool specification, giving LangChain4j's metadata its declared types back. */
  public static ToolSpecification decode(String json) {
    ToolSpecification spec = ToolSpecification.fromJson(json);
    Map<String, Object> metadata = spec.metadata();
    if (metadata == null || !(metadata.get(TYPED) instanceof List<?> keys)) {
      return spec;
    }
    Map<String, Object> typed = new LinkedHashMap<>(metadata);
    typed.remove(TYPED);
    if (keys.contains(SEARCH_BEHAVIOR)
        && metadata.get(SEARCH_BEHAVIOR) instanceof String behavior) {
      typed.put(SEARCH_BEHAVIOR, SearchBehavior.valueOf(behavior));
    }
    if (keys.contains(MCP_PARAM_HEADERS)
        && metadata.get(MCP_PARAM_HEADERS) instanceof List<?> mappings) {
      typed.put(MCP_PARAM_HEADERS, headers(mappings));
    }
    if (keys.contains(ICONS) && metadata.get(ICONS) instanceof List<?> icons) {
      try {
        typed.put(ICONS, Icons.typed(icons));
      } catch (NoClassDefFoundError e) {
        throw new IllegalStateException(
            "Tool '"
                + spec.name()
                + "' has MCP icons, which need dev.langchain4j:langchain4j-mcp on this worker",
            e);
      }
    }
    return withMetadata(spec, typed);
  }

  /**
   * Writes the header mappings, whose keys are lists, as a list of path and header pairs, and names
   * under {@link #TYPED} the keys whose values have a type that decoding gives back.
   */
  @Nullable
  private static Map<String, Object> jsonSafe(@Nullable Map<String, Object> metadata) {
    if (metadata == null) {
      return null;
    }
    Map<String, Object> safe = new LinkedHashMap<>(metadata);
    List<String> typed = new ArrayList<>();
    if (metadata.get(SEARCH_BEHAVIOR) instanceof SearchBehavior) {
      typed.add(SEARCH_BEHAVIOR);
    }
    if (metadata.get(ICONS) instanceof List<?> icons
        && icons.stream()
            .anyMatch(icon -> icon != null && MCP_ICON.equals(icon.getClass().getName()))) {
      typed.add(ICONS);
    }
    List<Map<String, Object>> mappings = mappings(metadata.get(MCP_PARAM_HEADERS));
    if (mappings != null) {
      safe.put(MCP_PARAM_HEADERS, mappings);
      typed.add(MCP_PARAM_HEADERS);
    }
    if (typed.isEmpty()) {
      return metadata;
    }
    safe.put(TYPED, typed);
    return safe;
  }

  /** The MCP client's header mappings as path and header pairs, or null if not in its form. */
  @Nullable
  private static List<Map<String, Object>> mappings(@Nullable Object value) {
    if (!(value instanceof Map<?, ?> headers) || headers.isEmpty()) {
      return null;
    }
    List<Map<String, Object>> mappings = new ArrayList<>();
    for (Map.Entry<?, ?> entry : headers.entrySet()) {
      if (!(entry.getKey() instanceof List<?>) || !(entry.getValue() instanceof String)) {
        // Not the MCP client's form: left as it is, and refused if JSON changes it.
        return null;
      }
      Map<String, Object> mapping = new LinkedHashMap<>();
      mapping.put(PATH, entry.getKey());
      mapping.put(HEADER, entry.getValue());
      mappings.add(mapping);
    }
    return mappings;
  }

  private static Map<List<String>, String> headers(List<?> mappings) {
    Map<List<String>, String> headers = new LinkedHashMap<>();
    for (Object mapping : mappings) {
      if (!(mapping instanceof Map<?, ?> fields)
          || !(fields.get(PATH) instanceof List<?> path)
          || !(fields.get(HEADER) instanceof String header)) {
        throw new IllegalArgumentException("Malformed " + MCP_PARAM_HEADERS + " tool metadata");
      }
      List<String> segments = new ArrayList<>();
      for (Object segment : path) {
        segments.add((String) segment);
      }
      headers.put(List.copyOf(segments), header);
    }
    return headers;
  }

  private static ToolSpecification withMetadata(
      ToolSpecification spec, Map<String, Object> metadata) {
    return spec.toBuilder().metadata(metadata).build();
  }

  @Nullable
  private static String firstNonJson(@Nullable Map<String, Object> metadata) {
    if (metadata == null) {
      return null;
    }
    for (Map.Entry<String, Object> entry : metadata.entrySet()) {
      if (!MCP_PARAM_HEADERS.equals(entry.getKey())
          && !ICONS.equals(entry.getKey())
          && !SEARCH_BEHAVIOR.equals(entry.getKey())
          && !ChatCodec.isJson(entry.getValue())) {
        return entry.getKey();
      }
    }
    return null;
  }

  private static ChatCodec.UnsupportedValueException unsupported(
      ToolSpecification spec, @Nullable String key, @Nullable RuntimeException cause) {
    if (key == null) {
      return new ChatCodec.UnsupportedValueException(
          "Tool '" + spec.name() + "' can't cross the activity boundary unchanged", cause);
    }
    Object value = spec.metadata().get(key);
    return new ChatCodec.UnsupportedValueException(
        "Metadata '"
            + key
            + "' of tool '"
            + spec.name()
            + "' holds a "
            + (value == null ? "null" : value.getClass().getTypeName())
            + ", which can't cross the activity boundary unchanged; keep tool metadata to JSON"
            + " values (strings, numbers, booleans, lists and maps)",
        cause);
  }

  /** Kept apart so that the optional MCP client is loaded only for tools that have icons. */
  private static final class Icons {
    private static final ObjectMapper JSON = new ObjectMapper();

    static List<Object> typed(List<?> icons) {
      List<Object> typed = new ArrayList<>();
      for (Object icon : icons) {
        typed.add(icon instanceof Map<?, ?> ? JSON.convertValue(icon, McpIcon.class) : icon);
      }
      return typed;
    }
  }
}
