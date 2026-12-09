"""Generate one Pydantic field definition."""

from __future__ import annotations

from .fieldspec import FieldSpec

__all__ = ["generate_field"]


def generate_field(name: str, type_: str, description: str | None = None) -> str:
    """Generate a Pydantic field definition string.

    Parameters
    ----------
    name:
        The field name.
    type_:
        The field type (e.g. ``"str"``, ``"int"``, ``"str | None"``).
    description:
        Optional field description.

    Returns
    -------
    str
        A string like ``name: str = Field(..., description="User name")``.
    """
    return FieldSpec(name=name, field_type=type_, description=description or "").source()
