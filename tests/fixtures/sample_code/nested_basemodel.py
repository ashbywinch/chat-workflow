"""Meeting minutes with a nested action item."""
from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import Renderable


class ActionItem(Renderable):
    """A single action item."""

    description: str = Field(..., description="What needs to be done", min_length=1)
    owner: str = Field(..., description="Who owns it", min_length=1)


class MinutesDraft(LLMValidated):
    """Structured meeting minutes."""

    _validation_rules: ClassVar[list[str]] = [
        "Every action item names what needs to be done and who owns it.",
    ]

    meeting_date: str = Field(..., description="When the meeting took place", min_length=1)
    action_items: list[ActionItem] = Field(..., description="Action items", min_length=1)

    @atomic_workflow_step
    @classmethod
    def create(cls) -> MinutesDraft:
        """Help someone create meeting minutes."""
        ...
