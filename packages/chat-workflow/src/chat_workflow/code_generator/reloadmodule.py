"""Reload an already-imported module by dotted path."""

from __future__ import annotations

from .codeverifier import CodeVerifier

__all__ = ["reload_module"]


def reload_module(path: str):
    """Reload an already-imported module.

    Parameters
    ----------
    path:
        Dotted module path of an already-imported module.

    Returns
    -------
    module
        The reloaded module.
    """
    return CodeVerifier.reload_module(path)
