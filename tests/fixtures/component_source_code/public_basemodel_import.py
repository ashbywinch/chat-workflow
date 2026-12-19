from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from chat_workflow import LLMValidated, atomic_workflow_step
from chat_workflow.rendering import Renderable


class Draft(LLMValidated):
    """A draft."""

    _validation_rules: ClassVar[list[str]] = ["A rule"]
    items: list[Item] = Field(default_factory=list, description="The items")

    @atomic_workflow_step
    @classmethod
    def create(cls, notes: str) -> Draft:
        ...


class Item(Renderable):
    """A nested record."""

    description: str = Field(..., min_length=1)
