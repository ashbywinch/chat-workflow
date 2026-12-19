"""A rendering that would display incorrectly."""

from __future__ import annotations

__all__ = ["RenderError"]


class RenderError(ValueError):
    """A rendering that would display incorrectly."""
