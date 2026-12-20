"""part_text: a user or feedback part's text, even when it carries rich content."""

from __future__ import annotations

from typing import Any

__all__ = ["part_text"]


def part_text(content: Any) -> str:
    """A user or feedback part's text, even when it carries rich content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(item if isinstance(item, str) else str(item) for item in content)
    return str(content)
