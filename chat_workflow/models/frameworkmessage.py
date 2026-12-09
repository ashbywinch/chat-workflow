"""An instruction the framework injects; the user did not say it."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.messages import UserPromptPart

__all__ = ["FrameworkMessage"]


class FrameworkMessage(BaseModel):
    """An instruction the framework injects; the user did not say it.

    The prefix is the wire marker the agent reads and the transcript projects
    to its own kind. It is a framework turn: an instruction from the framework,
    not something the user said, and not a system prompt.
    """

    model_config = ConfigDict(extra="forbid")

    PREFIX: ClassVar[str] = "[framework] "

    # The one instruction the framework adds on a rejection. The proposal and
    # the user's answer are already in the conversation; this says only what
    # the context does not: the framework wants a correction, not a fresh
    # derivation.
    CORRECTION: ClassVar[str] = (
        "Correct the result with only the changes the user asked for. Do not re-derive or re-present it."
    )

    text: str = Field(min_length=1, description="The instruction without the prefix.")

    def wire(self) -> str:
        """The marked text the model reads."""
        return f"{self.PREFIX}{self.text}"

    def part(self) -> UserPromptPart:
        """The framework turn that carries the instruction."""
        return UserPromptPart(self.wire())

    @classmethod
    def parse(cls, text: str) -> FrameworkMessage | None:
        """The framework message in a turn, or None when the user said it."""
        if not text.startswith(cls.PREFIX):
            return None
        body = text.removeprefix(cls.PREFIX).strip()
        return cls(text=body) if body else None
