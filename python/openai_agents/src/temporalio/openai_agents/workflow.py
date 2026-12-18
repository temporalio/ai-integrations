"""Workflow-specific primitives for working with the OpenAI Agents SDK in a workflow context"""

import asyncio
import collections.abc
import dataclasses
import functools
import inspect
import json
import re
import sys
import types
import typing
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import timedelta
from typing import Any

if sys.version_info >= (3, 14):
    import annotationlib  # type: ignore[reportUnreachable]

import nexusrpc
import typing_extensions
from agents import (
    ModelBehaviorError,
    RunContextWrapper,
    Tool,
    ToolOutputFileContent,
    ToolOutputImage,
    ToolOutputText,
    _debug,
    default_tool_error_function,
)
from agents.function_schema import (
    FuncSchema,
    function_schema,
    generate_func_documentation,
)
from agents.tool import (
    FunctionTool,
    ToolErrorFunction,
)
from pydantic import BaseModel, ValidationError

from temporalio import activity
from temporalio import workflow as temporal_workflow
from temporalio.common import Priority, RetryPolicy
from temporalio.exceptions import (
    ApplicationError,
    CancelledError,
    NexusOperationError,
    TemporalError,
)
from temporalio.openai_agents._errors import (
    AgentsWorkflowError as AgentsWorkflowError,
)
from temporalio.openai_agents._openai_runner import _track_tool_operation
from temporalio.openai_agents.sandbox._temporal_sandbox_client import (
    TemporalSandboxClient,
)
from temporalio.workflow import (
    ActivityCancellationType,
    ActivityConfig,
    NexusOperationCancellationType,
    VersioningIntent,
)

if typing.TYPE_CHECKING:
    from agents.mcp import MCPServer
    from agents.mcp.server import RequireApprovalSetting


def _parse_tool_arguments(schema: FuncSchema, input: str | None) -> BaseModel:
    """Parse and validate model-supplied tool arguments.

    Mirrors the Agents SDK's ``function_tool``, including leaving the input and
    validation details out of the error unless ``DONT_LOG_TOOL_DATA`` is disabled.

    Raises:
        ModelBehaviorError: If the input is not a JSON object matching the tool's parameters.
    """
    message = f"Invalid JSON input for tool {schema.name}"
    json_data: Any = {}
    json_error: json.JSONDecodeError | None = None
    try:
        if input:
            json_data = json.loads(input)
    except json.JSONDecodeError as e:
        json_error = e
    # Raised outside the except blocks so redacted errors do not chain the input
    if json_error is not None:
        if _debug.DONT_LOG_TOOL_DATA:
            raise ModelBehaviorError(message)
        raise ModelBehaviorError(f"{message}: {input}") from json_error
    if not isinstance(json_data, dict):
        raise ModelBehaviorError(f"{message}: expected a JSON object")
    validation_error: ValidationError | None = None
    try:
        return schema.params_pydantic_model(**json_data)
    except ValidationError as e:
        validation_error = e
    if _debug.DONT_LOG_TOOL_DATA:
        raise ModelBehaviorError(message)
    raise ModelBehaviorError(f"{message}: {validation_error}") from validation_error


async def _tool_argument_error(
    failure_error_function: ToolErrorFunction | None,
    ctx: RunContextWrapper[Any],
    error: ModelBehaviorError,
) -> str:
    """Format an argument error as the tool output returned to the model.

    Raises:
        ApplicationError: Non-retryable, if ``failure_error_function`` is None.
            Unlike ``ModelBehaviorError``, it fails the workflow instead of
            retrying the workflow task.
    """
    if failure_error_function is None:
        raise ApplicationError(
            str(error), type="ModelBehaviorError", non_retryable=True
        ) from error
    result = failure_error_function(ctx, error)
    if inspect.isawaitable(result):
        result = await result
    return result


# Workflows that started before tools sent structured outputs got every activity and
# Nexus tool result as a string, and may have branched on that.
_STRUCTURED_TOOL_OUTPUT_PATCH = "openai-agents-structured-tool-output"

_TOOL_OUTPUT_MODELS = (ToolOutputText, ToolOutputImage, ToolOutputFileContent)

# A ``type`` statement (Python 3.12+) and typing_extensions.TypeAliasType (4.6+) make
# aliases of different classes.
_TYPE_ALIAS_TYPES: tuple[Any, ...] = tuple(
    alias_type
    for alias_type in (
        getattr(typing, "TypeAliasType", None),
        getattr(typing_extensions, "TypeAliasType", None),
    )
    if alias_type is not None
)


# Far more steps than any real return type takes to resolve. An alias that names itself,
# through a union or its own type arguments, would otherwise be followed forever.
_MAX_TYPE_STEPS = 100


def _alias_value(annotation: Any) -> Any:
    """Return the type an alias names, with a generic alias's type arguments put in.

    Raises:
        Exception: If the alias's value can't be evaluated or doesn't take the arguments.
    """
    if isinstance(annotation, _TYPE_ALIAS_TYPES):
        return annotation.__value__
    # A generic alias given its arguments, such as Batch[ToolOutputImage].
    alias = typing.get_origin(annotation)
    value = alias.__value__
    params = alias.__type_params__
    args = typing.get_args(annotation)
    if len(args) != len(params):
        raise TypeError(f"{annotation} doesn't give one argument per type parameter")
    if any(value is param for param in params):
        return args[params.index(value)]
    # The value lists its parameters in the order they appear in it, which need not be
    # the alias's order, so each gets the argument the alias was given for it.
    parameters = getattr(value, "__parameters__", ())
    if not parameters:
        return value
    return value[tuple(args[params.index(param)] for param in parameters)]


def _unwrap(annotation: Any) -> Any:
    """Return the type ``annotation`` names, under any ``Annotated`` and type aliases.

    An alias that can't be resolved, or that names itself, is returned as it is, and
    names no tool output.
    """
    for _ in range(_MAX_TYPE_STEPS):
        origin = typing.get_origin(annotation)
        if origin is typing.Annotated:
            annotation = typing.get_args(annotation)[0]
        elif isinstance(annotation, _TYPE_ALIAS_TYPES) or isinstance(
            origin, _TYPE_ALIAS_TYPES
        ):
            try:
                annotation = _alias_value(annotation)
            except Exception:  # An alias that names nothing names no tool output.
                break
        else:
            break
    return annotation


def _union_members(annotation: Any) -> tuple[Any, ...] | None:
    """Return the types a union declares, with aliases and nested unions resolved.

    Returns None if that takes more than ``_MAX_TYPE_STEPS`` steps, as it would
    forever for an alias that names a union it is a member of.
    """
    members: list[Any] = []
    pending = [annotation]
    for _ in range(_MAX_TYPE_STEPS):
        if not pending:
            break
        member = _unwrap(pending.pop())
        origin = typing.get_origin(member)
        if origin is typing.Union or origin is types.UnionType:  # pyright: ignore[reportDeprecated]
            pending.extend(reversed(typing.get_args(member)))
        else:
            members.append(member)
    return None if pending else tuple(members)


def _tool_output_models(annotation: Any) -> tuple[type[BaseModel], ...]:
    """Return the text, image and file output models ``annotation`` declares.

    Returns no models unless ``annotation`` is one of these models (or a subclass), or
    a union of only such models.
    """
    members = _union_members(annotation)
    if not members or not all(
        isinstance(member, type) and issubclass(member, _TOOL_OUTPUT_MODELS)
        for member in members
    ):
        return ()
    # Only classes are left, which can be hashed; Annotated metadata may not be.
    return tuple(dict.fromkeys(members))


def _item_annotations(annotation: Any, count: int) -> list[Any] | None:
    """Return the declared type of each item of a list or tuple result of ``count`` items."""
    annotation = _unwrap(annotation)
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is tuple and args and args[-1] is not Ellipsis:
        return list(args) if len(args) == count else None
    if origin in (list, tuple, collections.abc.Sequence) and args:
        return [args[0]] * count
    return None


def _declares_tool_output(annotation: Any) -> bool:
    """Return whether ``annotation`` is a text, image or file output, or a list or tuple of them."""
    if _tool_output_models(annotation):
        return True
    annotation = _unwrap(annotation)
    args = [arg for arg in typing.get_args(annotation) if arg is not Ellipsis]
    return (
        typing.get_origin(annotation) in (list, tuple, collections.abc.Sequence)
        and bool(args)
        and all(_tool_output_models(arg) for arg in args)
    )


def _as_tool_output(value: Any, annotation: Any) -> BaseModel | None:
    """Return ``value`` as the one declared text, image or file output it fits, or None.

    A Nexus result was decoded with its declared type; if that is a single model, the
    decoded model is sent as it is. An activity result was decoded without its declared
    type, so a model arrives as the dict of the fields that were set. Only the Agents
    SDK's own models are rebuilt from those fields, because they are plain data. A
    subclass's validators, default factories or aliases would run again in the workflow
    and need not give back what the activity returned, so its value is not taken as a
    model. A model fits only if it has every field the value records, so an image's
    ``detail`` or a file's ``filename`` tells the two apart. A file and an image that
    only have a ``file_id`` fit both models; such a value is not taken as either.
    """
    models = _tool_output_models(annotation)
    if not models:
        return None
    if len(models) == 1 and isinstance(value, models[0]):
        return value
    if not all(model in _TOOL_OUTPUT_MODELS for model in models):
        return None
    fields = (
        value.model_dump(exclude_unset=True) if isinstance(value, BaseModel) else value
    )
    if not isinstance(fields, dict):
        return None
    fits = []
    for model in models:
        # Validation ignores fields the model doesn't have, so check them first.
        if not fields.keys() <= model.model_fields.keys():
            continue
        try:
            fits.append(model.model_validate(fields))
        except ValidationError:  # Fields that don't make the model keep the string.
            pass
    return fits[0] if len(fits) == 1 else None


def _structured_tool_output(result: Any, annotation: Any) -> Any | None:
    """Return ``result`` as text, image or file outputs if its declared type says so.

    A result whose declared type is one of these models, or a list or tuple of them,
    is returned as that model or list of models. Any other result returns None.
    """
    if isinstance(result, (list, tuple)):
        item_annotations = _item_annotations(annotation, len(result))
        if not result or item_annotations is None:
            return None
        items = [
            _as_tool_output(item, item_annotation)
            for item, item_annotation in zip(result, item_annotations)
        ]
        return items if all(item is not None for item in items) else None
    return _as_tool_output(result, annotation)


def _tool_output(result: Any, annotation: Any) -> Any:
    """Return an activity or Nexus operation result as the tool's output.

    If the activity's or operation's declared return type is a text, image or file
    output (``ToolOutputText``, ``ToolOutputImage``, ``ToolOutputFileContent``), or a
    list or tuple of them, the result goes to the Agents SDK as such, so the model
    receives it as it would from a ``function_tool``. Any other result, including one
    that would have to be rebuilt as a subclass of these models, and every result of a
    run that started before this behavior, is sent as its string form.

    Raises:
        ToolSerializationError: If the result is sent as a string and ``str()`` fails.
    """
    # Check the patch before rebuilding any model, so runs that started before this
    # behavior never run a model's validators.
    if _declares_tool_output(annotation) and temporal_workflow.patched(
        _STRUCTURED_TOOL_OUTPUT_PATCH
    ):
        structured = _structured_tool_output(result, annotation)
        if structured is not None:
            return structured
    try:
        return str(result)
    except Exception as e:
        raise ToolSerializationError(
            "You must return a string representation of the tool output, or something we can call str() on"
        ) from e


def _call_function(method: Any) -> Callable | None:
    """Return the function under a function, staticmethod, classmethod or partialmethod."""
    while isinstance(method, (staticmethod, classmethod, functools.partialmethod)):
        method = (
            method.func
            if isinstance(method, functools.partialmethod)
            else method.__func__
        )
    return method if inspect.isfunction(method) else None


def _generated_class_doc(cls: type) -> str | None:
    """Return the docstring dataclasses or namedtuple writes for a class that has none."""
    if dataclasses.is_dataclass(cls):
        try:
            # Format it as dataclasses did when it made the class.
            if sys.version_info >= (3, 14):
                signature = inspect.signature(  # type: ignore[reportUnreachable]
                    cls, annotation_format=annotationlib.Format.FORWARDREF
                )
                # 3.14 left a forward reference in the __init__ dataclasses generated
                # unevaluated, and the field keeps the reference from that time.
                annotate = getattr(cls.__init__, "__annotate__", None)
                # Python 3.15 generates the docstring lazily from the current signature.
                if sys.version_info[:2] == (3, 14) and getattr(
                    annotate, "__generated_by_dataclasses__", False
                ):
                    types = {n: f.type for n, f in cls.__dataclass_fields__.items()}
                    signature = signature.replace(
                        parameters=[
                            p.replace(annotation=types.get(p.name, p.annotation))
                            for p in signature.parameters.values()
                        ]
                    )
            else:
                signature = inspect.signature(cls)  # type: ignore[reportUnreachable]
            return cls.__name__ + str(signature).replace(" -> None", "")
        except (TypeError, ValueError):
            return cls.__name__
    fields = getattr(cls, "_fields", None)
    if issubclass(cls, tuple) and isinstance(fields, tuple):
        names = ", ".join(fields) + ("," if len(fields) == 1 else "")
        return f"{cls.__name__}({names})"
    return None


def _docstring(fn: Callable | None) -> str | None:
    """Return ``fn``'s docstring, unless it is missing, blank or not a string."""
    doc = fn.__doc__ if fn is not None else None
    return doc if isinstance(doc, str) and doc.strip() else None


def _type_hints(fn: Callable) -> dict[str, Any]:
    """Return ``fn``'s annotations resolved in its own module, keeping ``Annotated`` metadata.

    A ``None`` default leaves the declared parameter type and ``Annotated`` metadata intact.
    This resolves the function's own type parameters, such as ``T`` in ``def f[T]``.
    It skips the return annotation, which the tool doesn't use, so a function marked with
    ``@typing.no_type_check`` whose return type can't be resolved still gets its parameter types.
    """
    # inspect.get_annotations also reads __annotate__, which Python 3.14's update_wrapper
    # copies to a decorator in place of __annotations__.
    annotations = dict(inspect.get_annotations(fn))
    annotations.pop("return", None)
    return typing.get_type_hints(
        types.SimpleNamespace(__annotations__=annotations),
        globalns=getattr(inspect.unwrap(fn), "__globals__", {}),
        localns={p.__name__: p for p in getattr(fn, "__type_params__", ())},
        include_extras=True,
    )


def _class_doc(cls: type) -> str | None:
    """Return a class's own docstring, unless it has no summary or is one dataclasses or
    namedtuple wrote.
    """
    doc = _docstring(cls)
    # Such as a docstring that documents only the constructor's Args:.
    if doc is None or not _summary(inspect.cleandoc(doc)):
        return None
    if not doc.startswith(cls.__name__):
        return doc
    try:
        generated = _generated_class_doc(cls)
    except Exception:
        # dataclasses would have failed the same way, so it didn't write this docstring.
        return doc
    return None if doc == generated else doc


# The Google-style section headers the Agents SDK looks for, in any case. Its docstring parser
# reads one on a docstring's first line as plain text, so a description that starts with one is
# no summary.
_GOOGLE_SECTION = re.compile(
    r"(Args|Arguments|Params|Parameters|Returns|Raises):\s*$", re.IGNORECASE
)


def _summary(description: str | None) -> str | None:
    """Return ``description``, unless it is empty or starts with a Google section header."""
    if not description or _GOOGLE_SECTION.match(description.splitlines()[0]):
        return None
    return description


def _doc_summary(doc: str) -> str | None:
    """Return the summary function_schema would take from a docstring."""
    return _summary(
        generate_func_documentation(
            _tool_stand_in(lambda: None, "summary", {}, doc)
        ).description
    )


def _tool_stand_in(
    call: Callable, name: str, hints: dict[str, Any], doc: str | None
) -> Callable:
    """Wrap ``call`` with the name, docstring and annotations function_schema should read.

    A partial has no module globals, so ``hints`` are resolved in the function's own module.
    """
    stand_in = functools.partial(call)
    setattr(stand_in, "__name__", name)
    stand_in.__annotations__ = hints
    stand_in.__doc__ = doc
    return stand_in


def activity_as_tool(
    fn: Callable,
    *,
    task_queue: str | None = None,
    schedule_to_close_timeout: timedelta | None = None,
    schedule_to_start_timeout: timedelta | None = None,
    start_to_close_timeout: timedelta | None = None,
    heartbeat_timeout: timedelta | None = None,
    retry_policy: RetryPolicy | None = None,
    cancellation_type: ActivityCancellationType = ActivityCancellationType.TRY_CANCEL,
    activity_id: str | None = None,
    versioning_intent: VersioningIntent | None = None,
    summary: str | None = None,
    priority: Priority = Priority.default,
    strict_json_schema: bool = True,
    failure_error_function: ToolErrorFunction | None = default_tool_error_function,
) -> Tool:
    """Convert a single Temporal activity function to an OpenAI agent tool.

    This function takes a Temporal activity function and converts it into an
    OpenAI agent tool that can be used by the agent to execute the activity
    during workflow execution. The tool will automatically handle the conversion
    of inputs and outputs between the agent and the activity. Note that if you take a context,
    mutation will not be persisted, as the activity may not be running in the same location.

    For undocumented arguments, refer to :py:mod:`workflow` and :py:meth:`start_activity`

    Args:
        fn: A Temporal activity function to convert to a tool, a method passed as
            ``Class.method``, or a callable-class activity passed as its class. For a
            ``__call__`` set with ``functools.partialmethod``, the SDK runs an async one as
            sync before Python 3.13 and decodes its arguments without their types.
        strict_json_schema: Whether the tool should follow a strict schema.
            See https://openai.github.io/openai-agents-python/ref/tool/#agents.tool.FunctionTool.strict_json_schema
        failure_error_function: Formats the error text returned to the model
            when its arguments are not valid JSON or do not match the tool's
            parameters, so that it can retry. Defaults to the Agents SDK's
            ``default_tool_error_function``. If None, the workflow fails with a
            non-retryable ``ApplicationError`` of type ``ModelBehaviorError``.
            Errors raised by the activity itself are not handled by this
            function.

    Returns:
        An OpenAI agent tool that wraps the provided activity.

    Raises:
        ValueError: If the function is not decorated as a Temporal activity, or is a dynamic
            activity, which has no name; if it is a callable-class activity passed as an
            instance, or whose ``__call__`` is not a function, or a staticmethod, classmethod or
            ``functools.partialmethod`` over a function, can't be read, or takes keyword-only
            arguments; or if the activity takes ``**kwargs``. Errors from building the schema,
            such as the Agents SDK's ``UserError`` or pydantic's schema errors, propagate
            unchanged.

    Example:
        >>> @activity.defn
        >>> def process_data(input: str) -> str:
        ...     return f"Processed: {input}"
        >>>
        >>> # Create tool with custom activity options
        >>> tool = activity_as_tool(
        ...     process_data,
        ...     start_to_close_timeout=timedelta(seconds=30),
        ...     retry_policy=RetryPolicy(maximum_attempts=3),
        ...     heartbeat_timeout=timedelta(seconds=10)
        ... )
        >>> # Use tool with an OpenAI agent
    """
    ret = activity._Definition.from_callable(fn)
    if not ret:
        raise ValueError(
            "Bare function without tool and activity decorators is not supported"
        )
    if ret.name is None:
        raise ValueError("Input activity must have a name to be made into a tool")
    if not inspect.isclass(fn) and hasattr(type(fn), "__temporal_activity_definition"):
        raise ValueError(
            f"Pass the activity class {type(fn).__name__}, not an instance of it"
        )
    owner: type | None = None
    if inspect.isclass(fn):
        owner = fn
        # Workflow code references a callable-class activity by its class, but the worker's
        # registered instance runs __call__, so build the tool from __call__ as an instance binds
        # it: without the receiver of a method, classmethod or partialmethod, and with every
        # parameter of a staticmethod. The tool never calls this stand-in binding.
        calls = [vars(c)["__call__"] for c in fn.__mro__ if "__call__" in vars(c)]
        func = _call_function(calls[0]) if calls else None
        if func is None:
            raise ValueError(
                f"Activity class {fn.__name__} needs a __call__ that is a function, or a "
                "staticmethod, classmethod or functools.partialmethod over a function"
            )
        try:
            call = calls[0].__get__(object(), fn)
            hints = _type_hints(func)
            parameters = inspect.signature(call).parameters.values()
        except Exception as e:
            raise ValueError(
                f"Cannot build a tool from {fn.__name__}.__call__: {e}"
            ) from e
        # @activity.defn checks the constructor's signature, not __call__'s, so __call__ can
        # take keyword-only arguments, which run_activity can't pass.
        if any(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters):
            message = f"Activity class {fn.__name__} cannot take keyword-only arguments in __call__"
            if isinstance(calls[0], functools.partialmethod) and calls[0].keywords:
                message += (
                    ": its functools.partialmethod binds an argument by keyword, which makes"
                    " the arguments after it keyword-only"
                )
            raise ValueError(message)
        # __call__'s own docstring, else the class's, else that of a __call__ it inherits.
        doc = (
            _docstring(_call_function(vars(fn).get("__call__")))
            or _class_doc(fn)
            or next(filter(None, map(_docstring, map(_call_function, calls))), None)
        )
        fn = _tool_stand_in(call, fn.__name__, hints, doc)
    else:
        # Drop a first argument named `self`, however it is annotated, as before: a method passed
        # as Class.method, even one assigned from a module function, is registered bound to an
        # instance that fills it, and the function alone can't show how it is registered.
        # Partially apply it; the partial is never executed.
        params = list(inspect.signature(fn).parameters.keys())
        if len(params) > 0 and params[0] == "self":
            fn = _tool_stand_in(
                functools.partial(fn, None),
                fn.__name__,
                _type_hints(fn),
                fn.__doc__,
            )
    # run_activity passes only positional arguments, so it would drop the model's **kwargs.
    if any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(fn).parameters.values()
    ):
        raise ValueError(f"Activity {fn.__name__} cannot take **kwargs")
    schema = function_schema(fn)
    if owner is not None and not _summary(schema.description):
        # A __call__ docstring with only sections, such as `:param:` fields, a NumPy Parameters
        # section or a Google Args: section, has no summary; use the class's own, else none, so a
        # section is never shown as the summary. Keep the parameter descriptions, and keep it apart
        # from the summary argument, which labels the scheduled activity.
        class_doc = _class_doc(owner)
        class_summary = _doc_summary(class_doc) if class_doc else None
        schema = dataclasses.replace(schema, description=class_summary)

    async def run_activity(ctx: RunContextWrapper[Any], input: str) -> Any:
        try:
            params = _parse_tool_arguments(schema, input)
        except ModelBehaviorError as e:
            return await _tool_argument_error(failure_error_function, ctx, e)

        # Activities don't support keyword only arguments, so we can ignore the kwargs_dict return
        args, _ = schema.to_call_args(params)

        # Add the context to the arguments if it takes that
        if schema.takes_context:
            args = [ctx] + args
        result = await temporal_workflow.execute_activity(
            ret.name,  # type: ignore
            args=args,
            task_queue=task_queue,
            schedule_to_close_timeout=schedule_to_close_timeout,
            schedule_to_start_timeout=schedule_to_start_timeout,
            start_to_close_timeout=start_to_close_timeout,
            heartbeat_timeout=heartbeat_timeout,
            retry_policy=retry_policy,
            cancellation_type=cancellation_type,
            activity_id=activity_id,
            versioning_intent=versioning_intent,
            summary=summary or schema.description,
            priority=priority,
        )
        return _tool_output(result, ret.ret_type)

    return FunctionTool(
        name=schema.name,
        description=schema.description or "",
        params_json_schema=schema.params_json_schema,
        on_invoke_tool=run_activity,
        strict_json_schema=strict_json_schema,
    )


def nexus_operation_as_tool(
    operation: nexusrpc.Operation[Any, Any],
    *,
    service: type[Any],
    endpoint: str,
    schedule_to_close_timeout: timedelta | None = None,
    cancellation_type: NexusOperationCancellationType = NexusOperationCancellationType.WAIT_COMPLETED,
    strict_json_schema: bool = True,
    failure_error_function: ToolErrorFunction | None = default_tool_error_function,
) -> Tool:
    """Convert a Nexus operation into an OpenAI agent tool.

    This function takes a Nexus operation and converts it into an
    OpenAI agent tool that can be used by the agent to execute the operation
    during workflow execution. The tool will automatically handle the conversion
    of inputs and outputs between the agent and the operation.

    When a ``Runner.run`` agent run is cancelled, or stops because another tool
    failed with an error that fails the Workflow, the tool cancels the operation
    as ``cancellation_type`` says (``ABANDON`` sends no cancel request; with
    ``TRY_CANCEL`` the request may not be delivered), and the run waits for it
    before it raises. With the default, ``WAIT_COMPLETED``, the Workflow closes
    only after the operation has ended, unless the Workflow itself is cancelled
    before the operation has started. ``Runner.run_streamed`` does not wait.

    Args:
        operation: A Nexus operation to convert into a tool.
        service: The Nexus service class that contains the operation.
        endpoint: The Nexus endpoint to use for the operation.
        cancellation_type: How the operation is cancelled when the agent run
            stops. See :py:class:`temporalio.workflow.NexusOperationCancellationType`.
        strict_json_schema: Whether the tool should follow a strict schema
        failure_error_function: Formats the error text returned to the model
            when its arguments are not valid JSON or do not match the
            operation's input, so that it can retry. Defaults to the Agents
            SDK's ``default_tool_error_function``. If None, the workflow fails
            with a non-retryable ``ApplicationError`` of type
            ``ModelBehaviorError``. Errors raised by the operation itself are
            not handled by this function.

    Returns:
        An OpenAI agent tool that wraps the provided operation.

    Example:
        >>> @nexusrpc.service
        ... class WeatherService:
        ...     get_weather_object_nexus_operation: nexusrpc.Operation[WeatherInput, Weather]
        >>>
        >>> # Create tool with custom activity options
        >>> tool = nexus_operation_as_tool(
        ...     WeatherService.get_weather_object_nexus_operation,
        ...     service=WeatherService,
        ...     endpoint="weather-service",
        ... )
        >>> # Use tool with an OpenAI agent
    """

    def operation_callable(input: Any):  # type: ignore[reportUnusedParameter]
        raise NotImplementedError("This function definition is used as a type only")

    operation_callable.__annotations__ = {
        "input": operation.input_type,
        "return": operation.output_type,
    }
    operation_callable.__name__ = operation.name

    schema = function_schema(operation_callable)

    async def run_operation(ctx: RunContextWrapper[Any], input: str) -> Any:
        try:
            params = _parse_tool_arguments(schema, input)
        except ModelBehaviorError as e:
            return await _tool_argument_error(failure_error_function, ctx, e)

        nexus_client = temporal_workflow.create_nexus_client(
            service=service, endpoint=endpoint
        )
        args, _ = schema.to_call_args(params)
        assert len(args) == 1, "Nexus operations must have exactly one argument"
        [arg] = args
        # If a Runner.run agent run is cancelled, or fails with an error that fails the
        # Workflow, the runner waits for this operation, so Temporal delivers the operation's
        # cancel request before the Workflow closes. Tracking starts before the start
        # request: a cancelled task keeps waiting for the start to resolve, unless the
        # Workflow itself is cancelled.
        with _track_tool_operation() as tracked:
            try:
                handle = await nexus_client.start_operation(
                    operation,
                    arg,
                    schedule_to_close_timeout=schedule_to_close_timeout,
                    cancellation_type=cancellation_type,
                )
                result = await handle
            except NexusOperationError as e:
                # The run stopped and the Agents SDK cancelled this call. End it as
                # cancelled, so that asyncio and the Agents SDK do not log its error.
                if tracked.cancelled and isinstance(e.cause, CancelledError):
                    raise asyncio.CancelledError() from e
                raise
        return _tool_output(result, operation.output_type)

    return FunctionTool(
        name=schema.name,
        description=schema.description or "",
        params_json_schema=schema.params_json_schema,
        on_invoke_tool=run_operation,
        strict_json_schema=strict_json_schema,
    )


def temporal_sandbox_client(
    name: str,
    config: ActivityConfig | None = None,
) -> Any:
    """Create a sandbox client reference for use in a Temporal workflow ``RunConfig``.

    .. warning::
        This is experimental and may change in future versions.
        Use with caution in production environments.

    This returns a ``BaseSandboxClient`` that dispatches all sandbox operations
    as Temporal activities, targeting the ``SandboxClientProvider`` or
    ``OnHostSandboxClientProvider`` registered on the worker with the matching
    ``name``.

    Example::

        run_config = RunConfig(
            sandbox=SandboxRunConfig(
                client=temporal_sandbox_client("daytona"),
                options=DaytonaSandboxClientOptions(...),
            ),
        )

    Args:
        name: The name of the sandbox client provider registered on the
            worker.  Must match exactly.
        config: Optional activity configuration for controlling timeouts,
            retries, etc.  Defaults to a 5-minute ``start_to_close_timeout``.
    """
    return TemporalSandboxClient(name=name, config=config)


def stateless_mcp_server(
    name: str,
    config: ActivityConfig | None = None,
    cache_tools_list: bool = False,
    factory_argument: Any | None = None,
    require_approval: "RequireApprovalSetting" = None,
) -> "MCPServer":
    """A stateless MCP server implementation for Temporal workflows.

    .. deprecated:: 1.0.0
        Use :py:func:`temporal_mcp_server` instead.

    This uses a TemporalMCPServer of the same name registered with the OpenAIAgents plugin to implement
    durable MCP operations statelessly.

    This approach is suitable for simple use cases where connection overhead is acceptable
    and you don't need to maintain state between operations. It should be preferred to stateful when possible due to its
    superior durability guarantees.

    .. warning::
        Do not pass secrets, credentials, or API keys through ``factory_argument``. It is an
        activity argument, so it is recorded in workflow history and, without a payload codec,
        visible in the web UI. Resolve credentials worker-side inside the server factory
        instead.

    Args:
        name: A string name for the server. Should match that provided in the plugin.
        config: Optional activity configuration for MCP operation activities.
               Defaults to 1-minute start-to-close timeout.
        cache_tools_list: If true, the list of tools will be cached for the duration of the server
        factory_argument: Optional argument to be provided to the factory when producing an MCPServer.
               Must not contain secrets.
        require_approval: Optional OpenAI Agents approval policy for this server's tools, with the
               same values as ``MCPServerStdio(require_approval=...)``. Set it here: on the
               factory's server, any policy other than ``"never"``, ``False``, or only ``"never"``
               entries is rejected, callables included. A callable policy runs in the workflow and
               must be deterministic.
    """
    import warnings

    warnings.warn(
        "stateless_mcp_server() is deprecated; use temporal_mcp_server() instead",
        DeprecationWarning,
        stacklevel=2,
    )
    from temporalio.openai_agents._mcp import (
        _StatelessMCPServerReference,
    )

    return _StatelessMCPServerReference(
        name,
        config,
        cache_tools_list,
        factory_argument,
        require_approval=require_approval,
    )


def stateful_mcp_server(
    name: str,
    config: ActivityConfig | None = None,
    server_session_config: ActivityConfig | None = None,
    factory_argument: Any | None = None,
    require_approval: "RequireApprovalSetting" = None,
) -> AbstractAsyncContextManager["MCPServer"]:
    """A stateful MCP server implementation for Temporal workflows.

    .. deprecated:: 1.0.0
        Use :py:func:`temporal_mcp_server` instead.

    This wraps an MCP server to maintain a persistent connection throughout
    the workflow execution. It creates a dedicated worker that stays connected to
    the MCP server and processes operations on a dedicated task queue.

    This approach is more efficient for workflows that make multiple MCP calls,
    as it avoids connection overhead, but requires more resources to maintain
    the persistent connection and worker.

    The caller will have to handle cases where the dedicated worker fails, as Temporal is
    unable to seamlessly recreate any lost state in that case.

    .. warning::
        Do not pass secrets, credentials, or API keys through ``factory_argument``. It is an
        activity argument, so it is recorded in workflow history and, without a payload codec,
        visible in the web UI. Resolve credentials worker-side inside the server factory
        instead.

    Args:
        name: A string name for the server. Should match that provided in the plugin.
        config: Optional activity configuration for MCP operation activities.
               Defaults to 1-minute start-to-close and 30-second schedule-to-start timeouts.
        server_session_config: Optional activity configuration for the connection activity.
                       Defaults to 1-hour start-to-close timeout. That timeout is the longest the
                       block can stay open: the activity then times out, and its retry fails with
                       ``DedicatedWorkerFailure``. Raise it for long blocks, such as ones that wait
                       for a person, and set a ``heartbeat_timeout`` to notice a lost worker sooner.
        factory_argument: Optional argument to be provided to the factory when producing an MCPServer.
               Must not contain secrets.
        require_approval: Optional OpenAI Agents approval policy for this server's tools, with the
               same values as ``MCPServerStdio(require_approval=...)``. Set it here: on the
               factory's server, any policy other than ``"never"``, ``False``, or only ``"never"``
               entries is rejected, callables included. A callable policy runs in the workflow and
               must be deterministic.
    """
    import warnings

    warnings.warn(
        "stateful_mcp_server() is deprecated; use temporal_mcp_server() instead",
        DeprecationWarning,
        stacklevel=2,
    )
    from temporalio.openai_agents._mcp import (
        _StatefulMCPServerReference,
    )

    return _StatefulMCPServerReference(
        name,
        config,
        server_session_config,
        factory_argument,
        require_approval=require_approval,
    )


def temporal_mcp_server(
    name: str,
    activity_config: ActivityConfig | None = None,
    cache_tools_list: bool = True,
    factory_argument: Any = None,
    **server_options: Any,
) -> "MCPServer":
    """Create a durable MCP v2 server proxy for an OpenAI agent in a workflow.

    MCP operations execute as Activities using the server factory registered as
    ``OpenAIAgentsPlugin(mcp_servers={name: factory})``. The tool list is cached
    in workflow state by default. Set ``cache_tools_list=False`` to list tools on
    every OpenAI Agents turn.

    .. warning::
        Do not pass secrets, credentials, or API keys through ``factory_argument``. It is an
        activity argument, so it is recorded in workflow history and, without a payload codec,
        visible in the web UI. Resolve credentials worker-side inside the server factory
        instead.

    .. warning::
        A callable ``tool_filter`` executes in the workflow and must be deterministic. Do not
        read external state, perform I/O, use the system clock, or use nondeterministic randomness
        from the filter.

    Args:
        name: Name matching a server factory registered on the plugin.
        activity_config: Activity options for MCP operations. Defaults to a
            one-minute start-to-close timeout and a 10-second heartbeat
            timeout. Set ``heartbeat_timeout`` to ``None`` to turn heartbeats
            off.
        cache_tools_list: Whether to cache the tool list for this object.
        factory_argument: Non-secret value passed to the worker-side factory.
            A non-None value creates a fresh server for every Activity instead
            of using the worker connection cache.
        server_options: OpenAI Agents ``MCPServer`` options such as
            ``require_approval`` and ``failure_error_function``. Set them here:
            on the factory's server, a callable ``tool_filter``, a
            ``require_approval`` policy that can ask for approval, a
            ``tool_meta_resolver`` and tool guardrails are rejected.
    """
    try:
        from temporalio.mcp import TemporalMCPClient
        from temporalio.openai_agents._temporal_mcp_server import (
            _TemporalMCPServer,
        )
    except ImportError as err:
        raise RuntimeError(
            "temporal_mcp_server() requires the 'mcp' extra and MCP Python SDK "
            "v2; install temporalio-openai-agents[mcp]"
        ) from err

    return _TemporalMCPServer(
        TemporalMCPClient(
            name,
            activity_config=activity_config,
            cache_tools_list=cache_tools_list,
            factory_argument=factory_argument,
        ),
        **server_options,
    )


class ToolSerializationError(TemporalError):
    """Error that occurs when a tool output could not be serialized.

    This exception is raised when a tool (created from an activity or Nexus operation)
    returns a value that cannot be properly serialized for use by the OpenAI agent.
    A tool output whose declared type is not a text, image or file output
    (``ToolOutputText``, ``ToolOutputImage``, ``ToolOutputFileContent``), or a list or
    tuple of them, must be convertible to a string for the agent to process it.

    The error typically occurs when:
    - A tool returns a complex object that doesn't have a meaningful string representation
    - The returned object cannot be converted using str()
    - Custom serialization is needed but not implemented

    Example:
        >>> @activity.defn
        >>> def problematic_tool() -> ComplexObject:
        ...     return ComplexObject()  # This might cause ToolSerializationError

    To fix this error, ensure your tool returns string-convertible values or
    modify the tool to return a string representation of the result.
    """
