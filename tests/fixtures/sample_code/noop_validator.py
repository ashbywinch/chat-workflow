"""Meeting minutes with a rule that is never enforced."""
from __future__ import annotations

from typing import ClassVar

from pydantic import Field, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.mixins import LLMValidated


class MinutesDraft(LLMValidated):
    """Structured meeting minutes."""

    _validation_rules: ClassVar[list[str]] = [
        "Approval notes must be filled if any conditions were discussed.",
    ]

    meeting_date: str = Field(
        ..., description="When the meeting took place", min_length=1
    )
    approval_notes: str = Field(
        "", description="Notes about the approval", min_length=0
    )

    @model_validator(mode="after")
    def _require_notes(self) -> MinutesDraft:
        if not self.approval_notes:
            pass
        return self

    @atomic_workflow_step
    @classmethod
    def create(cls) -> MinutesDraft:
        """You help someone draft minutes. Ask what was decided, propose the
        part you inferred and ask for a reaction, then finish on agreement."""
        ...
