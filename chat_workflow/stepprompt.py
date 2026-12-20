"""Build one step's system prompt from its signature, docstring and result type.

The prompt is four sections — Types, Inputs, Output and the step's own
procedure — assembled once from the decorated function. The class holds the
function, the call-time kwargs and the result type every section reads, so a
section method never re-derives them.
"""

from __future__ import annotations

import inspect
import json
import types
import typing
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from .signature import Signature

__all__ = ["StepPrompt"]

# Internal params that the @atomic_workflow_step decorator consumes and should NOT
# appear in the auto-generated Inputs section of the system prompt.
# ``max_turns`` is an orchestration knob, not content; the model cannot use it.
_INTERNAL_PARAMS: frozenset[str] = frozenset(
    {"session", "debug", "self", "cls", "max_turns", "tools", "deps", "output_path"}
)


class StepPrompt:
    """The prompt sections for one decorated workflow step."""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        # lucidlint: ignore record-shape the call-time kwargs are arbitrary per workflow function
        runtime_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.func: Callable[..., Any] = func
        self.runtime_kwargs: dict[str, Any] = runtime_kwargs or {}
        self.signature: Signature = Signature(func)
        self._inspect_signature: inspect.Signature = inspect.signature(func)
        self.parameters: list[str] = list(self._inspect_signature.parameters)

    def types_section(self) -> str:
        """The ``## Types`` section: one schema per input type.

        The types are the Pydantic models behind the user-visible parameters.
        Each schema is ``model_json_schema()`` as emitted; nested models stay in
        its ``$defs``. The output type is not repeated here; the answer schema
        carries it.
        """
        models = self.input_models()
        if not models:
            return ""
        blocks = ["## Types"]
        for model in models:
            schema_data = self._without_titles(model.model_json_schema())
            schema = json.dumps(schema_data, indent=2)
            heading = f"### {model.__name__}"
            label = schema_data.get("description")
            if label:
                heading += f' — user label: "{label}"'
            blocks.append(f"{heading}\n```json\n{schema}\n```")
        return "\n\n".join(blocks)

    def inputs_section(self) -> str:
        """The ``## Inputs`` section: each input's type, presence and value."""
        lines = ["## Inputs"]
        for name in self.parameters:
            if name in _INTERNAL_PARAMS:
                continue
            type_ref = self.format_type_reference(self.signature.hint(name))
            value = self._effective_value(name)
            provided = self._is_provided(value)
            lines.append(f"- {name}: {type_ref} — {'provided' if provided else 'not provided'}")
            description = self.signature.description(name)
            if description:
                lines.append(f'  User label: "{description}"')
            if provided:
                rendered = json.dumps(self._jsonable(value), indent=2)
                lines.append(f"\n```json\n{rendered}\n```\n")
            else:
                lines.append(
                    "  No value was supplied for this run; the step runs without it. "
                    "Do not ask the user for it."
                )
        if len(lines) == 1:
            return ""
        return "\n".join(lines)

    def input_models(self) -> tuple[type[BaseModel], ...]:
        """The Pydantic models behind the user-visible parameters, in order."""
        models: list[type[BaseModel]] = []
        for name in self.parameters:
            if name in _INTERNAL_PARAMS:
                continue
            model = self._model_for_hint(self.signature.hint(name))
            if model is not None and model not in models:
                models.append(model)
        return tuple(models)

    def user_parameter_labels(self) -> dict[str, str]:
        """``{parameter name: its user-facing description}``, in signature order."""
        labels: dict[str, str] = {}
        for name in self.parameters:
            if name in _INTERNAL_PARAMS:
                continue
            description = self.signature.description(name)
            if description:
                labels[name] = description
        return labels

    @classmethod
    def format_type_reference(cls, hint: Any) -> str:
        """Render a type hint as a plain reference, e.g. ``list[Deliverable]``."""
        hint = Signature.unwrap(hint)
        if hint is None or hint is type(None):
            return "null"
        origin = typing.get_origin(hint)
        if origin is typing.Union or origin is types.UnionType:
            return " | ".join(cls.format_type_reference(arg) for arg in typing.get_args(hint))
        collection = cls._collection_reference(origin, hint)
        return collection if collection is not None else cls._named_reference(hint)

    @staticmethod
    def _without_titles(value: Any) -> Any:
        """Drop Pydantic's generated field titles; the user label is the name."""
        if isinstance(value, dict):
            return {
                key: StepPrompt._without_titles(item)
                for key, item in value.items()
                if key != "title"
            }
        if isinstance(value, list):
            return [StepPrompt._without_titles(item) for item in value]
        return value

    @classmethod
    def _collection_reference(cls, origin: Any, hint: Any) -> str | None:
        """Render a list, dict or tuple hint; None when the origin is not one."""
        if origin not in (list, dict, tuple):
            return None
        args = typing.get_args(hint)
        if origin is dict:
            if len(args) == 2:
                return (
                    f"dict[{cls.format_type_reference(args[0])}, "
                    f"{cls.format_type_reference(args[1])}]"
                )
            return "dict"
        name = origin.__name__
        if not args:
            return name
        return f"{name}[{', '.join(cls.format_type_reference(arg) for arg in args)}]"

    @staticmethod
    def _named_reference(hint: Any) -> str:
        """Render a class or any other named type by its name; fall back to text."""
        if hasattr(hint, "__name__"):
            return hint.__name__
        return str(hint)

    @classmethod
    def _model_for_hint(cls, hint: Any) -> type[BaseModel] | None:
        """Return the Pydantic model behind a parameter hint, if any."""
        hint = Signature.unwrap(hint)
        origin = typing.get_origin(hint)
        if origin is typing.Union or origin is types.UnionType:
            args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
            if len(args) == 1:
                return cls._model_for_hint(args[0])
            return None
        if isinstance(hint, type) and issubclass(hint, BaseModel):
            return hint
        if origin is list:
            args = typing.get_args(hint)
            if args:
                return cls._model_for_hint(args[0])
        return None

    def _effective_value(self, name: str) -> Any:
        if name in self.runtime_kwargs:
            return self.runtime_kwargs[name]
        param = self._inspect_signature.parameters.get(name)
        if param is not None and param.default is not inspect.Parameter.empty:
            return param.default
        return None

    @staticmethod
    def _is_provided(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, (list, tuple, set, dict)):
            return bool(value)
        return True

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, (list, tuple, set)):
            return [StepPrompt._jsonable(item) for item in value]
        if isinstance(value, dict):
            return {key: StepPrompt._jsonable(item) for key, item in value.items()}
        return value
