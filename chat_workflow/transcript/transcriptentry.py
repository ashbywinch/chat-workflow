"""TranscriptEntry: one line of the transcript, and whether a person saw it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from .prompts import FRAMEWORK_PROMPTS, USER_KINDS

__all__ = ["TranscriptEntry"]


class TranscriptEntry(NamedTuple):
    """One line of the transcript: what kind of turn, and its text."""

    kind: str
    text: str

    @property
    def is_conversational(self) -> bool:
        """Whether the turn belongs to the conversation a person had."""
        return self.kind in USER_KINDS

    @property
    def is_framework_prompt(self) -> bool:
        """Whether the framework spoke this user turn; a person never did."""
        return self.kind == "user" and self.text.strip() in FRAMEWORK_PROMPTS

    @property
    def is_delivered(self) -> bool:
        """Whether a person saw this turn."""
        return self.is_conversational and not self.is_framework_prompt

    @classmethod
    def delivered(cls, result: Sequence[TranscriptEntry]) -> list[TranscriptEntry]:
        """Only the user and assistant turns a person saw."""
        return [entry for entry in result if entry.is_delivered]

    @classmethod
    def without_repeats(cls, result: Sequence[TranscriptEntry]) -> list[TranscriptEntry]:
        """Each assistant line once: a retried attempt repeats the accepted one."""
        kept: list[TranscriptEntry] = []
        for entry in result:
            if entry.repeats_previous(kept):
                continue
            kept.append(entry)
        return kept

    def repeats_previous(self, kept: Sequence[TranscriptEntry]) -> bool:
        """Whether this assistant line repeats the assistant line just before it."""
        if not kept:
            return False
        previous = kept[-1]
        if previous.kind != "assistant" or self.kind != "assistant":
            return False
        return previous.text.strip() == self.text.strip()
