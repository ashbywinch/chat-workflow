from typing import ClassVar

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.mixins import LLMValidated


class Item(LLMValidated):
    """One item."""

    label: str | None = Field(default=None, description="Label")


class Draft(LLMValidated):
    """The artifact."""

    items: list[Item] = Field(..., description="Items")

    _validation_rules: ClassVar[list[str]] = ["Items are specific"]

    @atomic_workflow_step
    @classmethod
    def create(cls) -> "Draft":
        """Collect the items."""
        ...
