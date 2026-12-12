"""Render a stored run record's one transcript in a chosen view."""

from __future__ import annotations

import json
from typing import Any

from ..session_log import DetachedConversation, TranscriptSegment
from .load import load
from .render import render
from .renderdetached import render_detached
from .transcriptview import TranscriptView

__all__ = ["render_record"]


def render_record(
    record: dict[str, Any],  # lucidlint: ignore record-shape the record is the stored JSON document
    view: TranscriptView,
) -> str:
    """Render every session's stored messages, joined as the session tree.

    A detached conversation is stored beside the sessions; it is rendered in
    the audit view and omitted from the delivered view, exactly as when the
    run was live.
    """
    parts: list[str] = []
    for session in record.get("sessions") or []:
        messages = load(json.dumps(session["messages"]))
        if session.get("detached"):
            text = render_detached(
                DetachedConversation(
                    label=session.get("title") or "detached conversation",
                    messages=messages,
                    result=session.get("result"),
                    error=session.get("error"),
                    duration_s=session.get("duration_s"),
                ),
                view=view,
            )
        else:
            segments = [TranscriptSegment(**segment) for segment in session.get("segments") or []]
            text = render(messages, view=view, result=session.get("result"), segments=segments or None)
        if text:
            parts.append(text)
    return "\n---\n".join(parts)
