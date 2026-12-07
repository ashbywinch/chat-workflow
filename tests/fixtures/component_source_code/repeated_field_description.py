from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import workflow_step


class MinutesDraft(BaseModel):
    """Structured meeting minutes."""

    key_decisions: list[str] = Field(
        ..., description="Important decisions agreed upon during the meeting", min_length=1
    )

    @workflow_step
    @classmethod
    def create(cls) -> MinutesDraft:
        """You help someone capture important decisions agreed upon during the meeting."""
        ...
