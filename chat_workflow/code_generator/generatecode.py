"""Generate Python source from text, or from a class name and its fields."""

from __future__ import annotations

from collections.abc import Sequence

from .codegenerator import CodeGenerator
from .fieldspec import FieldSpec

__all__ = ["generate_code"]


def generate_code(
    source: str | None = None,
    *,
    class_name: str | None = None,
    fields: Sequence[FieldSpec] | None = None,
) -> str:
    """Generate Python source code.

    Parameters
    ----------
    source:
        A string of Python code to format / pass through.
    class_name:
        Name of the class to generate (requires ``fields``).
    fields:
        The fields describing the class attributes.

    Returns
    -------
    str
        The generated Python source code.
    """
    if source is not None:
        return CodeGenerator.formatted_source(source)

    if class_name is not None and fields is not None:
        return CodeGenerator(class_name=class_name, fields=fields).code()

    raise TypeError(
        "generate_code() requires either a positional ``source`` argument "
        "or keyword arguments ``class_name`` and ``fields``."
    )
