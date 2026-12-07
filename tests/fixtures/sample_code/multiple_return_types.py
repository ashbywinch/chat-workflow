"""Two independent artifacts with workflows."""
from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import workflow_step


class Invoice(BaseModel):
    """An invoice."""

    amount: float = Field(..., description="Invoice amount")

    @workflow_step
    @classmethod
    def create(cls) -> Invoice:
        """Create an invoice."""
        ...


class Receipt(BaseModel):
    """A receipt."""

    total: float = Field(..., description="Receipt total")

    @workflow_step
    @classmethod
    def create(cls) -> Receipt:
        """Create a receipt."""
        ...
