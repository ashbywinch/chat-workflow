"""Render a stored run record's one transcript in a chosen view."""

from __future__ import annotations

import json
from typing import Any

from ..session_log import TranscriptSegment
from .load import load
from .render import render
from .transcriptview import TranscriptView

__all__ = ["render_record"]


def render_record(
    record: dict[str, Any],  # lucidlint: ignore record-shape the record is the stored JSON document
    view: TranscriptView,
) -> str:
    """Render every session's stored messages, joined as the session tree."""
    parts: list[str] = []
    for session in record.get("sessions") or []:
        messages = load(json.dumps(session["messages"]))
        segments = [TranscriptSegment(**segment) for segment in session.get("segments") or []]
        text = render(messages, view=view, result=session.get("result"), segments=segments or None)
        if text:
            parts.append(text)
    return "\n---\n".join(parts)
