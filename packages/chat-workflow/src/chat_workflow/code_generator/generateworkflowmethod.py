"""Generate a workflow classmethod for a model class."""

from __future__ import annotations

from .codegenerator import CodeGenerator

__all__ = ["generate_workflow_method"]


def generate_workflow_method(class_name: str) -> str:
    """Generate an ``@atomic_workflow_step`` / ``@classmethod`` decorated method.

    Parameters
    ----------
    class_name:
        Name of the class this method belongs to (used in docstring).

    Returns
    -------
    str
        A multi-line string with decorators and method body.
    """
    return CodeGenerator(class_name=class_name).workflow_method()
