from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class MinutesDraft(BaseModel):
    """Structured meeting minutes that capture what happened, decisions made, and action items assigned."""

    meeting_date: str = Field(..., description="When the meeting took place", min_length=1)

    @atomic_workflow_step
    @classmethod
    def create(cls) -> MinutesDraft:
        """You help someone create structured meeting minutes that capture what happened,
        decisions made, and action items assigned. Ask about the date and decisions."""
        ...
