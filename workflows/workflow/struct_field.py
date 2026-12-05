"""A single field in the generated Pydantic model."""

from __future__ import annotations

from typing import override

from pydantic import Field

from chat_workflow.rendering import Renderable, RenderContext, plain_type

__all__ = ["StructField"]

class StructField(Renderable):
    """A single field in the generated Pydantic model.

    Describes the field's name, Python type expression, and any Pydantic
    Field() kwargs that should be applied. The type_expr and field_def_kwargs
    use string values because they will be serialized into generated Python code.
    """

    name: str = Field(
        ...,
        description="Field name (e.g. 'action_owner', 'description')",
        min_length=1,
    )
    type_expr: str = Field(
        ...,
        description=(
            "Python type expression as a string (e.g. 'str', 'list[str]', "
            "'list[ActionItem]'). A nested record is defined in the structure's "
            "`nested_models` and referenced here by its name."
        ),
        min_length=1,
    )
    field_def_kwargs: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Pydantic Field kwargs as string key-value pairs (e.g. {'description': '...', 'min_length': '1'})"
        ),
    )
    field_type_hint: str = Field(
        "",
        description=(
            "The user's words for this field's type, copied from the domain "
            "spec (for example 'date' or 'list of person names'). Empty means "
            "the type expression is described instead."
        ),
    )
    field_description: str = Field(
        "",
        description=(
            "What the field means in the user's world, copied from the domain "
            "spec's field description."
        ),
    )

    @override
    def render(self, context: RenderContext) -> str:
        """Say the field in the domain's words, with its plain-language type."""
        hint = self.field_type_hint or plain_type(self.type_expr)
        name = self.name.replace("_", " ")
        if self.field_description:
            return f"{name}: {self.field_description} ({hint})"
        return f"{name}: {hint}"
