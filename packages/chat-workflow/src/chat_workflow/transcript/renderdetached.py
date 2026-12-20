"""render_detached: a conversation made beside the session's own transcript."""

from __future__ import annotations

from ..session_log import DetachedConversation
from .render import render
from .transcriptview import TranscriptView

__all__ = ["render_detached"]


def render_detached(
    conversation: DetachedConversation,
    *,
    view: TranscriptView = TranscriptView.AUDIT,
) -> str:
    """Render a detached conversation in the audit view, or nothing delivered.

    The rule judge is not a turn the user saw. Audit keeps it as evidence: the
    request and the messages it produced, including its reasoning. Delivered is
    the conversation a person had, so it has no detached blocks.
    """
    if view is TranscriptView.DELIVERED:
        return ""
    lines = [f"[detached] {conversation.label}"]
    text = render(conversation.messages, view=view, result=conversation.result)
    lines.append(text or "(no messages were recorded)")
    if conversation.error:
        lines.extend(["[error]", conversation.error])
    if conversation.duration_s is not None:
        lines.append(f"[duration] {conversation.duration_s:.0f}s")
    usage = conversation.usage
    if usage.requests or usage.total_tokens:
        lines.append(
            f"[usage] {usage.requests} request(s), "
            f"{usage.input_tokens} input tokens, {usage.output_tokens} output tokens"
        )
    return "\n".join(lines)
