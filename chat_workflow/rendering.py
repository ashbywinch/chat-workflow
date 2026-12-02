"""Rendering a typed result for the person reading the conversation.

A step's result is internal: it is what the caller returns. The proposal and
summary turns are for a person, so the record itself renders them — it knows
its own shape and the words the user uses. The framework owns the contract:

- **surface** — a line-oriented chat transcript, or a terminal. Both are plain
  text, so a rendering is wrapped to a line width and printed literally.
- **audience** — the user. The record speaks the user's words; the renderer
  never exposes a schema field name or a Python type expression, and never
  censors what the user wrote.
- **guardrail** — ``render_result`` validates every rendering before it can
  reach the transcript: no control characters, no HTML, and no line wider than
  the surface. It checks **display**, not vocabulary: a user's domain may
  legitimately contain "**", "#", or "|", and those are shown as typed.

Every render is for the user. The renderer prints the record's own values and
fixed user-facing labels; it must not add schema labels of its own. Each result
model implements :class:`Renderable`; a list of records renders item by item. A
step that allows an empty list renders nothing; the result's other fields say
why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from .annotations import user_labels

__all__ = [
    "RenderContext",
    "RenderError",
    "RenderSurface",
    "Renderable",
    "plain_type",
    "render_result",
    "validate_rendering",
    "without_full_stop",
]


class RenderSurface(StrEnum):
    """Where the text is displayed."""

    CHAT = "chat"
    CLI = "cli"


class RenderError(ValueError):
    """A rendering that would display incorrectly."""


@dataclass(frozen=True)
class RenderContext:
    """Where the text is displayed, and how wide a line may be.

    The audience is always the user: a developer reads the transcript, not a
    rendering. A record that needs another record's words carries them itself
    (``StructField.field_type_hint``) rather than reaching through a context.
    """

    surface: RenderSurface = RenderSurface.CHAT
    max_line: int = 120


class Renderable(BaseModel):
    """A record that can describe itself to a person.

    The default is a projection of the record's labeled fields. A record
    overrides :meth:`render` only to format a nested shape; the override may
    not add a claim the record does not hold.
    """

    def render(self, context: RenderContext) -> str:
        labels = user_labels(self)
        lines: list[str] = []
        for name in type(self).model_fields:
            if name not in labels:
                continue
            rendered = _render_value(getattr(self, name), context)
            if not rendered:
                continue
            phrase = labels[name].phrase
            # A label phrased as a question takes its answer, not a colon.
            question = phrase.rstrip().endswith("?")
            if "\n" in rendered:
                lines.append(phrase if question else f"{phrase}:")
                lines.extend(
                    f"  {line}" if line else line
                    for line in rendered.splitlines()
                )
            else:
                lines.append(
                    f"{phrase} {rendered}" if question else f"{phrase}: {rendered}"
                )
        return "\n".join(lines)


def without_full_stop(text: str) -> str:
    """A value used mid-sentence, so appending a full stop does not double it."""
    return text.strip().rstrip(".")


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
        spaced = "".join(
            f" {character}" if character.isupper() else character
            for character in text
        )
        plain = spaced.replace("_", " ").strip().casefold()
    return plain + (" (optional)" if optional else "")


def render_result(value: Any, context: RenderContext) -> str:
    """Render a step's typed result, or ``""`` when there is nothing to show.

    A record may render itself; otherwise its labeled fields are the
    rendering. The default is a projection of the object, not a composition:
    it can only say what the object holds, so it cannot invent a claim.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        blocks = [render_result(item, context) for item in value]
        return "\n".join(block for block in blocks if block)
    if isinstance(value, Renderable):
        return validate_rendering(value.render(context), context)
    raise RenderError(
        f"{type(value).__name__} is not a Renderable record; a user-facing "
        "proposal needs a model with labeled fields or a render()."
    )


def _render_value(value: Any, context: RenderContext) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return _render_list(value, context)
    if isinstance(value, BaseModel):
        return render_result(value, context)
    return str(value).strip()


def _render_list(
    values: Any,
    context: RenderContext,
    # A short list of phrases reads as one sentence; past this it becomes
    # bullets. The number is a reading limit, not a data limit.
    inline_limit: int = 80,
) -> str:
    items = [_render_value(item, context) for item in values]
    items = [item for item in items if item]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    # A list of records is a list of blocks; a list of short phrases is one
    # sentence. The distinction is the value's kind, not its length alone.
    records = any(isinstance(item, Renderable) for item in values)
    if (
        not records
        and all("\n" not in item for item in items)
        and sum(map(len, items)) <= inline_limit
    ):
        return "; ".join(items)
    return "\n".join(_bullet(item) for item in items)


def _bullet(item: str) -> str:
    first, *rest = item.splitlines()
    return "- " + first + "".join(f"\n  {line}" for line in rest)


def _wrap_line(line: str, width: int) -> str:
    """Wrap one line at spaces, keeping its indentation on continuation lines."""
    indent = line[: len(line) - len(line.lstrip())]
    continuation = indent + ("  " if line.lstrip().startswith("- ") else "")
    words = line.split()
    if not words:
        return line
    lines: list[str] = []
    current = indent
    for word in words:
        candidate = f"{current} {word}" if current.strip() else indent + word
        if len(candidate) <= width:
            current = candidate
            continue
        if not current.strip():
            raise RenderError(
                f"A single word is {len(word)} characters; the limit is {width}."
            )
        lines.append(current.rstrip())
        current = continuation + word
    if current.strip():
        lines.append(current.rstrip())
    return "\n".join(lines)


def validate_rendering(text: str, context: RenderContext) -> str:
    """Wrap long lines and reject text that would display incorrectly."""
    if not text:
        return ""
    text = "\n".join(_wrap_line(line, context.max_line) for line in text.splitlines())
    if "\x1b" in text or "\r" in text:
        raise RenderError("A rendering must not carry control characters.")
    if re.search(r"<[a-zA-Z/]", text):
        raise RenderError("A rendering must not contain HTML.")
    return text
