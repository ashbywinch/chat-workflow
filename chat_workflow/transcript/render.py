"""render: the transcript as text, in the delivered or audit view."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic_ai.messages import ModelMessage

from ..session_log import TranscriptSegment
from .entries import entries
from .transcriptentry import TranscriptEntry
from .transcriptview import TranscriptView

__all__ = ["render"]


def render(
    messages: Sequence[ModelMessage],
    *,
    view: TranscriptView = TranscriptView.AUDIT,
    result: Any = None,
    segments: Sequence[TranscriptSegment] | None = None,
) -> str:
    """The transcript as text, in the delivered or audit view.

    ``result`` is the validated value the workflow produced. With it, the raw
    structured answer is not repeated as a turn; the result takes its place.
    Without it (a failed run), the audit view keeps the raw answer as evidence
    of what went wrong.

    ``segments`` marks each step's slice of the concatenated transcript. The
    delivered view needs it: a session log holds several steps, each with its
    own final answer, and only the step's own answer may be dropped as
    internal. A chat-off step's turns are dropped entirely — no user saw them.
    """
    if view is TranscriptView.DELIVERED and segments:
        parts = _user_segment_entries(messages, segments)
    else:
        parts = _conversation_entries(messages, view, result)
    if result is not None:
        parts.append(_structured_result_entry(result, view))
    return "\n---\n".join(f"[{kind}]\n{text}" for kind, text in parts)


def _user_segment_entries(
    messages: Sequence[ModelMessage],
    segments: Sequence[TranscriptSegment],
) -> list[TranscriptEntry]:
    # Steps cover slices of the log; the composite's own turns (echoes and
    # spoken messages) sit in the gaps between them and must stay: they are
    # exactly what the user saw happen between steps.
    ranges: list[tuple[int, int, bool]] = []
    cursor = 0
    for segment in segments:
        if segment.start > cursor:
            ranges.append((cursor, segment.start, True))
        ranges.append((segment.start, segment.end, segment.chat))
        cursor = segment.end
    if cursor < len(messages):
        ranges.append((cursor, len(messages), True))
    parts: list[TranscriptEntry] = []
    for start, end, chat in ranges:
        if not chat:
            continue
        parts.extend(entries(messages[start:end], view=TranscriptView.DELIVERED))
    return parts


def _conversation_entries(
    messages: Sequence[ModelMessage],
    view: TranscriptView,
    result: Any,
) -> list[TranscriptEntry]:
    parts: list[TranscriptEntry] = []
    for entry in entries(messages, view=view):
        if entry.kind == "output":
            # In the audit view a failed run keeps its last answer as
            # evidence. A judge never sees it: the raw envelope is internal.
            if view is TranscriptView.AUDIT and result is None:
                parts.append(entry)
            continue
        parts.append(entry)
    return parts


def _structured_result_entry(result: Any, view: TranscriptView) -> TranscriptEntry:
    if view is TranscriptView.DELIVERED:
        return TranscriptEntry(
            kind="structured-result",
            text="(the workflow produced its validated result)",
        )
    rendered = (
        result.model_dump_json(indent=2)
        if hasattr(result, "model_dump_json")
        else json.dumps(result, indent=2, default=str)
    )
    return TranscriptEntry(kind="structured-result", text=rendered)
