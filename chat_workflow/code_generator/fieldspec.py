"""One field of a generated model: its name, type and optional description."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FieldSpec"]


@dataclass(frozen=True, kw_only=True)
class FieldSpec:
    """One field of a generated class: its name, type and optional description."""

    name: str
    field_type: str
    description: str = ""

    def source(self) -> str:
        """This field as one Pydantic field declaration, without indentation."""
        if self.description:
            return f'{self.name}: {self.field_type} = Field(..., description="{self.description}")'
        return f"{self.name}: {self.field_type} = Field(...)"
