"""Say a type expression in business words, not Python syntax."""

from __future__ import annotations

from typing import Any

__all__ = ["plain_type"]


def plain_type(type_expr: Any) -> str:
    """Say a type expression in business words, not Python syntax."""
    text = str(type_expr).strip()
    optional = text.endswith("| None") or text.startswith("Optional[")
    text = text.replace("| None", "").strip()
    if text.startswith("Optional[") and text.endswith("]"):
        text = text[len("Optional[") : -1]
    if text == "str":
        plain = "text"
    elif text in {"int", "float"}:
        plain = "a number"
    elif text == "bool":
        plain = "yes or no"
    elif text.startswith("list[") and text.endswith("]"):
        plain = "a list of " + plain_type(text[len("list[") : -1])
    elif text.startswith("dict[") or text == "dict":
        plain = "a set of values"
    else:
        spaced = "".join(f" {character}" if character.isupper() else character for character in text)
        plain = spaced.replace("_", " ").strip().casefold()
    return plain + (" (optional)" if optional else "")
