"""A record that can describe itself to a person."""

from __future__ import annotations

from pydantic import BaseModel

from ..annotations import user_labels
from .rendercontext import RenderContext
from .rendering import Rendering

__all__ = ["Renderable"]


class Renderable(BaseModel):
    """A record that can describe itself to a person.

    The default is a projection of the record's public fields. A
    :class:`UserLabel` supplies the phrase when present; an unlabeled field
    falls back to its name with underscores read as spaces. A record overrides
    :meth:`render` only to format a nested shape; the override may not add a
    claim the record does not hold.
    """

    def render(self, context: RenderContext) -> str:
        renderer = Rendering(context)
        labels = user_labels(self)
        lines: list[str] = []
        for name in type(self).model_fields:
            if name.startswith("_"):
                continue
            rendered = renderer.value(getattr(self, name))
            if not rendered:
                continue
            phrase = labels[name].phrase if name in labels else name.replace("_", " ")
            # A label phrased as a question takes its answer, not a colon.
            question = phrase.rstrip().endswith("?")
            if "\n" in rendered:
                lines.append(phrase if question else f"{phrase}:")
                lines.extend(f"  {line}" if line else line for line in rendered.splitlines())
            else:
                lines.append(f"{phrase} {rendered}" if question else f"{phrase}: {rendered}")
        return "\n".join(lines)
