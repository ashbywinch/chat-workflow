"""A single field in the generated Pydantic model."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["StructField"]

class StructField(BaseModel):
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
        description=("Python type expression as a string (e.g. 'str', 'list[str]', 'list[ActionItem]')"),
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
