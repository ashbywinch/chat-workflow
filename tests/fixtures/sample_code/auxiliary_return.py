"""Meeting minutes whose methods also return a helper type."""
from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import Renderable


class RevisionSummary(Renderable):
    """A short report of what a revision changed."""

    summary: str = Field(..., description="What changed", min_length=1)


class MeetingMinutes(LLMValidated):
    """Structured meeting minutes."""

    _validation_rules: ClassVar[list[str]] = [
        "Every decision names what was decided and why.",
    ]

    meeting_date: str = Field(
        ..., description="When the meeting took place", min_length=1
    )
    decisions: list[str] = Field(..., description="Decisions made", min_length=1)

    @atomic_workflow_step
    @classmethod
    def create(cls) -> MeetingMinutes:
        """You help someone draft minutes. Ask what was decided, propose the
        part you inferred and ask for a reaction, then finish on agreement."""
        ...

    @atomic_workflow_step
    @classmethod
    def update(cls, minutes: MeetingMinutes) -> MeetingMinutes:
        """You help someone correct existing minutes. Ask what should change,
        propose the one change you inferred and ask for a reaction, then finish
        on agreement."""
        ...

    @atomic_workflow_step
    @classmethod
    def summarize_revision(cls) -> RevisionSummary:
        """You help someone describe what a revision changed. Ask what
        changed, then finish."""
        ...
