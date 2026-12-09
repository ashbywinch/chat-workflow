"""Render a typed result for the person reading the conversation."""

from __future__ import annotations

from typing import Any

from .rendercontext import RenderContext
from .rendering import Rendering

__all__ = ["render_result"]


def render_result(value: Any, context: RenderContext) -> str:
    """Render a step's typed result, or ``""`` when there is nothing to show."""
    return Rendering(context).result(value)
