"""Where a rendering is displayed."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["RenderSurface"]


class RenderSurface(StrEnum):
    """Where the text is displayed."""

    CHAT = "chat"
    CLI = "cli"
