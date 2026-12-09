"""Generate a complete ``InteractiveEntity`` subclass."""

from __future__ import annotations

from collections.abc import Sequence

from .codegenerator import CodeGenerator
from .fieldspec import FieldSpec

__all__ = ["generate_class"]


def generate_class(
    name: str,
    fields: Sequence[FieldSpec],
    validation_rules: str | None = None,
) -> str:
    """Generate a complete ``InteractiveEntity`` subclass.

    Parameters
    ----------
    name:
        The class name.
    fields:
        The fields of the generated class.
    validation_rules:
        Optional validation rule string. When provided, a
        ``_validation_rules`` class attribute and a ``@model_validator``
        method are generated.

    Returns
    -------
    str
        Complete Python source code for the class.
    """
    return CodeGenerator(class_name=name, fields=fields).class_definition(validation_rules)
