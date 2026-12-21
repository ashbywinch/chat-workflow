"""Reject a rendering that would display incorrectly."""

from __future__ import annotations

from .rendercontext import RenderContext
from .rendering import Rendering

__all__ = ["validate_rendering"]


def validate_rendering(text: str, context: RenderContext) -> str:
    """Wrap long lines and reject text that would display incorrectly."""
    return Rendering(context).validate(text)
