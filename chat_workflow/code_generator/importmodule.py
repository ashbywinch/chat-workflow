"""Dynamically import a module by dotted path."""

from __future__ import annotations

from .codeverifier import CodeVerifier

__all__ = ["import_module"]


def import_module(path: str):
    """Dynamically import a module by dotted path.

    Parameters
    ----------
    path:
        Dotted module path (e.g. ``"workflows.evaluation_criteria"``).

    Returns
    -------
    module or None
        The imported module, or ``None`` if the path could not be imported.
    """
    return CodeVerifier.import_module(path)
