"""Payload converter that keeps the fields of a Locus ``ToolOutput``."""

from __future__ import annotations

import json
from typing import Any

from pydantic_core import to_json

from locus.tools.output import ToolOutput
from temporalio.api.common.v1 import Payload
from temporalio.contrib.pydantic import PydanticPayloadConverter
from temporalio.converter import CompositePayloadConverter, EncodingPayloadConverter

_ENCODING = "json/locus-tool-output"


class _ToolOutputPayloadConverter(EncodingPayloadConverter):
    """Encodes a ``ToolOutput`` with its error flag and structured content.

    ``ToolOutput`` is a ``str``, so the JSON converter would keep only its
    text: a tool Activity that returns a failure would be recorded as a
    success. One that carries nothing but text is left to the JSON converter
    and stays a plain string in Event History.
    """

    @property
    def encoding(self) -> str:
        """The encoding this converter writes and reads."""
        return _ENCODING

    def to_payload(self, value: Any) -> Payload | None:
        """Encode a ``ToolOutput`` that carries more than text; skip the rest."""
        if not isinstance(value, ToolOutput):
            return None
        if (
            value.structured_content is None
            and not value.content_blocks
            and not value.is_error
        ):
            return None
        return Payload(
            metadata={"encoding": _ENCODING.encode()},
            data=to_json(
                {
                    "text": value.text,
                    "structured_content": value.structured_content,
                    "content_blocks": value.content_blocks,
                    "is_error": value.is_error,
                }
            ),
        )

    def from_payload(self, payload: Payload, type_hint: type | None = None) -> Any:
        """Rebuild the ``ToolOutput``."""
        del type_hint
        fields = json.loads(payload.data)
        return ToolOutput(
            fields["text"],
            structured_content=fields["structured_content"],
            content_blocks=fields["content_blocks"],
            is_error=fields["is_error"],
        )


class LocusPayloadConverter(PydanticPayloadConverter):
    """The Pydantic payload converter, plus ``ToolOutput`` with all its fields."""

    def __init__(self) -> None:
        """Put the ``ToolOutput`` converter ahead of the Pydantic ones."""
        super().__init__()
        CompositePayloadConverter.__init__(
            self, _ToolOutputPayloadConverter(), *self.converters.values()
        )
