"""Meeting minutes plus an unrelated invoice."""
from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class Invoice(BaseModel):
    """An invoice."""

    amount: float = Field(..., description="Invoice amount")


class MinutesDraft(BaseModel):
    """Structured meeting minutes."""

    meeting_date: str = Field(..., description="When the meeting took place", min_length=1)

    @atomic_workflow_step
    @classmethod
    def create(cls) -> MinutesDraft:
        """Help someone create meeting minutes."""
        ...
