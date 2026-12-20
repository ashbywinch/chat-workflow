"""render_call_trace: a session tree as the call trace a judge reads."""

from __future__ import annotations

from typing import Any

from .trace import Trace

__all__ = ["render_call_trace"]


def render_call_trace(
    session: Any,
    *,
    result: Any = None,
    title: str | None = None,
) -> str:
    """Render a session tree as the call trace a judge reads.

    Every block is ``[origin] label`` followed by its content, separated by
    blank lines. The origin says who produced the text: ``user``/``assistant``
    are conversational turns; ``step-input``/``step-output``/``result`` are
    typed values, never turns. A child session carries its own label, so a
    longer run reads as calls in and out rather than one undifferentiated
    conversation.
    """
    lines: list[str] = []
    if title:
        lines.append(f"[trace] {title}")
    Trace(session, lines, root=True).append()
    if result is not None:
        lines.append("")
        lines.append(f"[result] {title or 'result'}")
        lines.extend(Trace.indented_json(result, ""))
    return "\n".join(lines)
