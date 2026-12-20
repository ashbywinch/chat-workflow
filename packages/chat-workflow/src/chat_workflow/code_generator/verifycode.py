"""Format generated code, then hold it to ``ruff check``."""

from __future__ import annotations

from .codeverifier import CodeVerifier

__all__ = ["verify_code"]


def verify_code(code: str) -> str:
    """Format generated code, then hold it to ``ruff check``.

    Formatting is deterministic and semantics-preserving. A lint violation is
    raised, never auto-fixed: the caller (or the model that produced the code)
    is the one that has to correct it.
    """
    return CodeVerifier(code).verify()
