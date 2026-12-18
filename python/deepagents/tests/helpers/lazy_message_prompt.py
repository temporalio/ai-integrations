"""A message initialized on the first passthrough import."""

from langchain_core.messages import HumanMessage

PROMPT = HumanMessage(content="Module prompt")
EXPLICIT_PROMPT = HumanMessage(content="Explicit module prompt", id="lc_explicit")
