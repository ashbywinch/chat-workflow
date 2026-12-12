"""Minimal component."""
from __future__ import annotations

from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class Skeleton(BaseModel):
    """A bare-bones model."""

    name: str = Field(..., description="Name", min_length=1)

    @atomic_workflow_step
    @classmethod
    def create(cls) -> Skeleton:
        """You help someone name a thing. Ask what it is called, then return
        success."""
        ...
