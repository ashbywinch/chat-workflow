"""Render a typed result for the person reading the conversation."""

from __future__ import annotations

import re
from typing import Any, ClassVar

from pydantic import BaseModel

from .rendercontext import RenderContext
from .rendererror import RenderError

__all__ = ["Rendering"]


class Rendering:
    """Render records and values for the user, in one surface's width."""

    # A short list of phrases reads as one sentence; past this it becomes
    # bullets. The number is a reading limit, not a data limit.
    INLINE_LIST_LIMIT: ClassVar[int] = 80

    def __init__(self, context: RenderContext) -> None:
        self.context: RenderContext = context

    def result(self, value: Any) -> str:
        """Render a step's typed result, or ``""`` when there is nothing to show.

        A record may render itself; otherwise its labeled fields are the
        rendering. The default is a projection of the object, not a composition:
        it can only say what the object holds, so it cannot invent a claim.
        """
        from .renderable import Renderable  # lucidlint: ignore inline-import the pair is a cycle

        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "\n".join(block for block in (self.result(item) for item in value) if block)
        if isinstance(value, Renderable):
            return self.validate(value.render(self.context))
        raise RenderError(
            f"{type(value).__name__} is not a Renderable record; a user-facing "
            "proposal needs a model with labeled fields or a render()."
        )

    def value(self, value: Any) -> str:
        """Render one field value inside a record."""

        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, (list, tuple)):
            return self._render_list(value)
        if isinstance(value, BaseModel):
            return self.result(value)
        return str(value).strip()

    def _render_list(self, values: Any) -> str:
        from .renderable import Renderable  # lucidlint: ignore inline-import the pair is a cycle

        items = [self.value(item) for item in values]
        items = [item for item in items if item]
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        # A list of records is a list of blocks; a list of short phrases is one
        # sentence. The distinction is the value's kind, not its length alone.
        records = any(isinstance(item, Renderable) for item in values)
        if self._reads_as_one_sentence(items, records):
            return "; ".join(items)
        return "\n".join(self._bullet(item) for item in items)

    @classmethod
    def _reads_as_one_sentence(cls, items: list[str], records: bool) -> bool:
        """Short, single-line phrases read as one sentence; everything else is bullets."""
        return not records and all("\n" not in item for item in items) and sum(map(len, items)) <= cls.INLINE_LIST_LIMIT

    @staticmethod
    def _bullet(item: str) -> str:
        first, *rest = item.splitlines()
        return "- " + first + "".join(f"\n  {line}" for line in rest)

    @staticmethod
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
                raise RenderError(f"A single word is {len(word)} characters; the limit is {width}.")
            lines.append(current.rstrip())
            current = continuation + word
        if current.strip():
            lines.append(current.rstrip())
        return "\n".join(lines)

    def validate(self, text: str) -> str:
        """Wrap long lines and reject text that would display incorrectly."""
        if not text:
            return ""
        text = "\n".join(self._wrap_line(line, self.context.max_line) for line in text.splitlines())
        if "\x1b" in text or "\r" in text:
            raise RenderError("A rendering must not carry control characters.")
        if re.search(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s+[^<>]*?)?/?>", text):
            raise RenderError("A rendering must not contain HTML.")
        return text
