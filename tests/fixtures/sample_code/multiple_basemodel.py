from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class Invoice(BaseModel):
    """An invoice."""
    amount: float = Field(..., description="Invoice amount")

    @atomic_workflow_step
    @classmethod
    def create(cls, context: str):
        ...


class Receipt(BaseModel):
    """A receipt — different artifact type."""
    date: str = Field(..., description="Receipt date")
