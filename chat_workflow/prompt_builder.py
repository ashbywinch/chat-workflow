"""Build system prompt sections from function signatures and docstrings.

This module provides utilities for introspecting decorated workflow
functions and generating structured sections (parameters, formatted
docstrings) for inclusion in LLM system prompts.

It is consumed by the ``@workflow_step`` / ``@composite_workflow_step`` decorator machinery
    in :mod:`chat_workflow.decorators`.
"""

import inspect
import json
import re
import types
import typing
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from .metadata import get_param_description, get_typed_hint, unwrap_annotated

__all__ = [
    "build_inputs_section",
    "build_output_section",
    "build_types_section",
    "format_docstring",
    "format_type_reference",
    "input_models",
    "user_parameter_labels",
]

# Internal params that the @workflow_step decorator consumes and should NOT
# appear in the auto-generated Inputs section of the system prompt.
# ``max_turns`` is an orchestration knob, not content; the model cannot use it.
_INTERNAL_PARAMS: frozenset[str] = frozenset(
    {"session", "debug", "self", "cls", "max_turns", "tools", "deps", "output_path"}
)


def format_docstring(docstring: str | None, **kwargs) -> str:
    """Format a docstring with kwargs, supporting method calls like {var.method()}.

    Python's str.format() does NOT support method calls - {obj.method()} is
    parsed as accessing an attribute named 'method()' (with parens as part
    of the name). This function pre-processes the docstring to evaluate
    such method calls before delegating to str.format().

    Args:
        docstring: The raw docstring template, or None.
        **kwargs: Variables to interpolate into the docstring.

    Returns:
        The formatted docstring, or an empty string if docstring was
        None or empty.
    """
    if not docstring:
        return ""

    # Remove the source indentation before formatting; otherwise every prompt
    # inherits the method's 8-12 space gutter.
    docstring = inspect.cleandoc(docstring)

    # Pattern to match {identifier.method_name()} - method calls on objects
    # This handles cases like {initial_object.model_dump()}
    method_pattern = re.compile(r"\{(\w+)\.(\w+)\(\)\}")

    def replace_method_call(match: re.Match[str]) -> str:
        var_name = match.group(1)
        method_name = match.group(2)

        if var_name not in kwargs:
            # Let str.format handle missing keys (will raise KeyError)
            return match.group(0)

        obj = kwargs[var_name]
        method = getattr(obj, method_name, None)

        if method is None or not callable(method):
            # Method doesn't exist, return original placeholder
            return match.group(0)

        # Call the method and return string representation
        result = method()
        return str(result) if not isinstance(result, str) else result

    # Pre-process method calls
    processed = method_pattern.sub(replace_method_call, docstring)

    try:
        return processed.format(**kwargs)
    except KeyError:
        return processed


def _model_for_hint(hint: Any) -> type[BaseModel] | None:
    """Return the Pydantic model behind a parameter hint, if any.

    Handles ``Model``, ``list[Model]``, ``Model | None`` and
    ``list[Model] | None`` (including ``Annotated`` wrappers).
    """
    hint = unwrap_annotated(hint)
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(args) == 1:
            return _model_for_hint(args[0])
        return None
    if isinstance(hint, type) and issubclass(hint, BaseModel):
        return hint
    if origin is list:
        args = typing.get_args(hint)
        if args:
            return _model_for_hint(args[0])
    return None


def input_models(func: Callable[..., Any]) -> tuple[type[BaseModel], ...]:
    """The Pydantic models behind the user-visible parameters, in order.

    Input objects are part of the prompt's vocabulary: their field names and
    descriptions reach the model through the Types section, so the model
    needs the user-facing phrase for each of them for the same reason it needs
    one for the result.
    """
    models: list[type[BaseModel]] = []
    for name in inspect.signature(func).parameters:
        if name in _INTERNAL_PARAMS:
            continue
        model = _model_for_hint(get_typed_hint(func, name))
        if model is not None and model not in models:
            models.append(model)
    return tuple(models)


def user_parameter_labels(func: Callable[..., Any]) -> dict[str, str]:
    """``{parameter name: its user-facing description}``, in signature order.

    A parameter name is internal; the author already wrote the phrase to use
    in the ``Annotated`` description, so the vocabulary section can map one to
    the other without the step prompt restating it.
    """
    labels: dict[str, str] = {}
    for name in inspect.signature(func).parameters:
        if name in _INTERNAL_PARAMS:
            continue
        description = get_param_description(func, name)
        if description:
            labels[name] = description
    return labels


def format_type_reference(hint: Any) -> str:
    """Render a type hint as a plain reference, e.g. ``list[Deliverable]``.

    ``Annotated`` wrappers are removed; a union renders each member; ``None``
    becomes ``null``; a model renders by class name. The reference names the
    type; it does not repeat the type's schema.
    """
    hint = unwrap_annotated(hint)
    if hint is None or hint is type(None):
        return "null"
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        return " | ".join(format_type_reference(arg) for arg in typing.get_args(hint))
    collection = _collection_reference(origin, hint)
    return collection if collection is not None else _named_reference(hint)


def _collection_reference(origin: Any, hint: Any) -> str | None:
    """Render a list, dict or tuple hint; None when the origin is not one."""
    if origin not in (list, dict, tuple):
        return None
    args = typing.get_args(hint)
    if origin is dict:
        if len(args) == 2:
            return f"dict[{format_type_reference(args[0])}, {format_type_reference(args[1])}]"
        return "dict"
    name = origin.__name__
    if not args:
        return name
    return f"{name}[{', '.join(format_type_reference(arg) for arg in args)}]"


def _named_reference(hint: Any) -> str:
    """Render a class or any other named type by its name; fall back to text."""
    if hasattr(hint, "__name__"):
        return hint.__name__
    return str(hint)


def build_types_section(func: Callable[..., Any]) -> str:
    """Build the ``## Types`` section: one schema per input type.

    The types are the Pydantic models behind the user-visible parameters.
    Each schema is ``model_json_schema()`` as emitted; nested models stay in
    its ``$defs``. The output type is not repeated here; the answer schema
    carries it.
    """
    models = input_models(func)
    if not models:
        return ""
    blocks = ["## Types"]
    for model in models:
        schema = json.dumps(model.model_json_schema(), indent=2)
        blocks.append(f"### {model.__name__}\n```json\n{schema}\n```")
    return "\n\n".join(blocks)


def _effective_value(
    func: Callable[..., Any],
    name: str,
    # lucidlint: ignore record-shape the call-time kwargs are arbitrary per workflow function
    runtime_kwargs: dict[str, Any],
) -> Any:
    if name in runtime_kwargs:
        return runtime_kwargs[name]
    param = inspect.signature(func).parameters[name]
    if param.default is not inspect.Parameter.empty:
        return param.default
    return None


def _is_provided(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def build_inputs_section(
    func: Callable[..., Any],
    # lucidlint: ignore record-shape the call-time kwargs are arbitrary per workflow function
    runtime_kwargs: dict[str, Any],
) -> str:
    """Build the ``## Inputs`` section: each input's type, presence and value."""
    sig = inspect.signature(func)
    lines = ["## Inputs"]
    for name in sig.parameters:
        if name in _INTERNAL_PARAMS:
            continue
        type_ref = format_type_reference(get_typed_hint(func, name))
        value = _effective_value(func, name, runtime_kwargs)
        provided = _is_provided(value)
        lines.append(f"- {name}: {type_ref} — {'provided' if provided else 'not provided'}")
        description = get_param_description(func, name)
        if description:
            lines.append(f"  {description}")
        if provided:
            rendered = json.dumps(_jsonable(value), indent=2)
            lines.append(f"\n```json\n{rendered}\n```\n")
        else:
            lines.append(
                "  No value was supplied for this run; the step runs without it. "
                "Do not ask the user for it."
            )
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def build_output_section(return_type: Any) -> str:
    """Build the ``## Output`` section: the return type and the answer line."""
    if return_type is None:
        return ""
    return f"## Output\n\n{format_type_reference(return_type)}\n\nReturn the Output as the answer."
