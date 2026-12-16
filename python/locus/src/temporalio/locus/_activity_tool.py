"""Expose a Temporal activity to a Locus agent as a tool."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, get_args, get_type_hints

from pydantic import TypeAdapter

from locus.tools.context import ToolContext
from locus.tools.decorator import Tool, tool
from locus.tools.output import ToolOutput
from temporalio import activity, workflow


def activity_as_tool(
    activity_fn: Callable[..., Any],
    *,
    idempotent: bool = False,
    **activity_options: Any,
) -> Tool:
    """Return a Locus ``Tool`` that runs ``activity_fn`` as a Temporal activity.

    The tool takes its name from the activity, and its description and
    parameters from the function's docstring and signature, as ``@tool`` does.
    ``activity_options`` are the options of ``workflow.execute_activity``
    (``start_to_close_timeout``, ``retry_policy`` and so on). ``idempotent`` is
    Locus's own flag: the agent reuses the result of a repeated call.
    """
    defn = activity._Definition.from_callable(activity_fn)
    if defn is None or not defn.name:
        raise ValueError(
            "activity_as_tool needs a function decorated with @activity.defn"
        )
    if (
        activity_options.get("start_to_close_timeout") is None
        and activity_options.get("schedule_to_close_timeout") is None
    ):
        raise ValueError(
            f"activity_as_tool({defn.name}) needs start_to_close_timeout or "
            "schedule_to_close_timeout"
        )
    name = defn.name
    # Resolve the annotations where the activity was written. Under
    # ``from __future__ import annotations`` they are strings, and Locus would
    # look the names up in this module instead. A name that cannot be resolved
    # raises here, as it does in ``@tool``.
    hints = get_type_hints(activity_fn, include_extras=True)
    signature = inspect.signature(activity_fn)
    for parameter in signature.parameters.values():
        # Locus fills such a parameter with the run's live ToolContext, which
        # cannot be sent to an Activity: its state would arrive as a dict.
        if parameter.name in ("ctx", "context") or _is_tool_context(
            hints.get(parameter.name)
        ):
            raise ValueError(
                f"activity_as_tool({defn.name}): parameter {parameter.name!r} "
                "would receive Locus's ToolContext, which cannot be sent to an "
                "Activity. Pass the values the Activity needs as its own "
                "parameters, or read the context in a @tool in the Workflow."
            )
    result_type = _result_type(hints.get("return"))
    parameters = [
        p.replace(annotation=hints.get(p.name, p.annotation))
        for p in signature.parameters.values()
        if p.name != "self"
    ]
    signature = signature.replace(
        parameters=parameters,
        return_annotation=hints.get("return", signature.return_annotation),
    )

    async def run(**kwargs: Any) -> Any:
        bound = signature.bind(**kwargs)
        bound.apply_defaults()
        args = list(bound.arguments.values())
        return await workflow.execute_activity(
            name, args=args, result_type=result_type, **activity_options
        )

    # Locus builds the tool's schema from the function it is given, so give the
    # dispatcher the activity's own name, docstring and parameters.
    run.__name__ = name
    run.__qualname__ = name
    run.__doc__ = activity_fn.__doc__
    run.__signature__ = signature  # type: ignore[attr-defined]
    run.__annotations__ = {k: v for k, v in hints.items() if k != "self"}
    return tool(name=name, idempotent=idempotent)(run)


def _is_tool_context(hint: Any) -> bool:
    if isinstance(hint, type):
        return issubclass(hint, ToolContext)
    return any(_is_tool_context(arg) for arg in get_args(hint))


def _mentions_tool_output(hint: Any) -> bool:
    if isinstance(hint, type):
        return issubclass(hint, ToolOutput)
    return any(_mentions_tool_output(arg) for arg in get_args(hint))


def _result_type(hint: Any) -> type | None:
    """Return the type to decode the activity's result as, if it declares one.

    With it the workflow hands Locus the value the activity returned (a
    dataclass, a Pydantic model), which Locus formats as it does a ``@tool``
    result, and not the dict its JSON decodes to.
    """
    if hint is None or hint is Any or hint is type(None):
        return None
    # The payload converter rebuilds a ToolOutput itself; one that is only
    # text is a plain string, which is what Locus needs.
    if _mentions_tool_output(hint):
        return None
    try:
        TypeAdapter(hint)
    except Exception:
        # A return type the converter cannot rebuild is decoded as plain JSON.
        return None
    return hint
