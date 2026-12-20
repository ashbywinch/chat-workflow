"""The validation rules declared on one field."""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["FieldRules"]



class FieldRules(NamedTuple):
    """The validation rules declared on one field."""

    field_name: str
    rules: list[str]
