"""Where a rendering is displayed, and how wide a line may be."""

from __future__ import annotations

from dataclasses import dataclass

from .rendersurface import RenderSurface

__all__ = ["RenderContext"]


@dataclass(frozen=True)
class RenderContext:
    """Where the text is displayed, and how wide a line may be.

    The audience is always the user: a developer reads the transcript, not a
    rendering. A record that needs another record's words carries them itself
    (``StructField.field_type_hint``) rather than reaching through a context.
    """

    surface: RenderSurface = RenderSurface.CHAT
    max_line: int = 120
