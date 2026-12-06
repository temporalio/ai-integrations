"""Text, image and file tool outputs, shared by the payload converter and the tools."""

from __future__ import annotations

import typing

from agents import ToolOutputFileContent, ToolOutputImage, ToolOutputText

TOOL_OUTPUT_MODELS = (ToolOutputText, ToolOutputImage, ToolOutputFileContent)

# Payload metadata naming the tool output model a value was encoded from. With
# ``exclude_unset`` the data has no ``type``, so a file and an image that only have a
# ``file_id`` encode the same. Keeping the type out of the data leaves the payload,
# and every value decoded from it, as they were.
TOOL_OUTPUT_TYPES = "openai-agents-tool-output-types"


def tool_output_types(value: typing.Any) -> typing.Any:
    """Return the ``type`` of a tool output model, or of each item of a list or tuple.

    A list or tuple gets one entry per item, None for an item that isn't a tool output
    model. Returns None if ``value`` holds no tool output model.
    """
    if isinstance(value, TOOL_OUTPUT_MODELS):
        return value.type
    if isinstance(value, (list, tuple)) and any(
        isinstance(item, TOOL_OUTPUT_MODELS) for item in value
    ):
        return [
            item.type if isinstance(item, TOOL_OUTPUT_MODELS) else None
            for item in value
        ]
    return None


class ToolResult:
    """An activity or Nexus tool's result, and the tool output types its payload names.

    ``value`` is decoded as the result always was; ``types`` is None, a type, or a list
    with one type or None per item.
    """

    def __init__(self, value: typing.Any, types: typing.Any) -> None:
        """Hold a decoded result and the types its payload names."""
        self.value = value
        self.types = types


class ToolResultHint:
    """A result type the tools pass so that the converter returns a ``ToolResult``."""

    value_hint: typing.ClassVar[typing.Any] = None


_HINTS: dict[typing.Any, type[ToolResultHint]] = {}


def tool_result_hint(value_hint: typing.Any) -> type[ToolResultHint]:
    """Return the result type that decodes a payload as ``value_hint`` into a ``ToolResult``."""
    try:
        return _HINTS[value_hint]
    except KeyError:
        hint = type("ToolResultHint", (ToolResultHint,), {"value_hint": value_hint})
        _HINTS[value_hint] = hint
        return hint
    except TypeError:
        # An unhashable hint isn't cached.
        return type("ToolResultHint", (ToolResultHint,), {"value_hint": value_hint})
