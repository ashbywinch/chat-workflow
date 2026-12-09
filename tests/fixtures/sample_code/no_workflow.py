from __future__ import annotations

from pydantic import BaseModel, Field


class MinutesDraft(BaseModel):
    """Structured meeting minutes."""

    meeting_date: str = Field(..., description="When the meeting took place")
    attendees: list[str] = Field(..., description="People who attended", min_length=1)

    @classmethod
    def create(cls, context: str):
        """Create meeting minutes."""
        ...
