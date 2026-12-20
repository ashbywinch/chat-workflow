"""A value used mid-sentence."""

from __future__ import annotations

__all__ = ["without_full_stop"]


def without_full_stop(text: str) -> str:
    """A value used mid-sentence, so appending a full stop does not double it."""
    return text.strip().rstrip(".")
