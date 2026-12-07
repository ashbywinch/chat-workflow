"""TranscriptView: which record a reader gets."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["TranscriptView"]


class TranscriptView(StrEnum):
    """Which record a reader gets.

    ``DELIVERED`` is the conversation a person saw and a judge grades: the
    user's turns and the assistant's delivered replies. ``AUDIT`` is the whole
    record for debugging: every attempt, the rejection that answered it, the
    framework prompts, thinking and tool traffic.
    """

    DELIVERED = "delivered"
    AUDIT = "audit"
