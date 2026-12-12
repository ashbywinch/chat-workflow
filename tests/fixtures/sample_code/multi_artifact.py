"""Multi-artifact component."""
from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class Invoice(BaseModel):
    """An invoice."""
    amount: float = Field(..., description="Amount")

    @atomic_workflow_step
    @classmethod
    def create(cls, context: str):
        ...


class Timesheet(BaseModel):
    """A timesheet — completely different artifact."""
    hours: float = Field(..., description="Hours worked")
