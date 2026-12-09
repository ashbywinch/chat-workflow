"""render_session_tree: a session and its children, each with its own result."""

from __future__ import annotations

from typing import Any

from .render import render
from .transcriptview import TranscriptView

__all__ = ["render_session_tree"]


def render_session_tree(
    session: Any,
    *,
    view: TranscriptView = TranscriptView.AUDIT,
) -> str:
    """Render a session and its children, each with its own final result.

    This is the generic transcript of a session tree: the CLI can export it,
    an eval can record it, and a nested run reads as the calls it made. Each
    session contributes its own conversation and its own result; a child's
    result is never rendered against the parent's conversation.
    """
    parts: list[str] = []
    for item in session.walk():
        text = render(
            item.state.messages,
            view=view,
            result=item.state.final_result,
            segments=item.state.segments,
        )
        if text:
            parts.append(text)
    return "\n---\n".join(parts)
