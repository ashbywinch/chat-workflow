"""Generate a model validator that enforces one business rule."""

from __future__ import annotations

from .codegenerator import CodeGenerator

__all__ = ["generate_model_validator"]


def generate_model_validator(rule: str, field_name: str | None = None) -> str:
    """Generate a ``@model_validator`` decorated method.

    Parameters
    ----------
    rule:
        Validation rule string (e.g. ``"name must be non-empty"``). The first
        word is used as the field name unless ``field_name`` is provided.
    field_name:
        Optional explicit field name. If omitted, the first word of ``rule``
        is used.

    Returns
    -------
    str
        A multi-line string with import, decorator, and method body.
    """
    return CodeGenerator.model_validator(rule, field_name)
