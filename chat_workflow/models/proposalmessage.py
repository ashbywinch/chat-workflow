"""ProposalMessage: the framework's display of a result for confirmation."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ProposalMessage"]


class ProposalMessage(BaseModel):
    """The framework showing the typed result to the user for confirmation.

    The prefix is the wire marker the agent reads and the transcript projects to
    its own kind. It is a framework frame, not an assistant turn: a rendered
    result can carry question-shaped field labels, and they are not questions
    the assistant asked.
    """

    model_config = ConfigDict(extra="forbid")

    PREFIX: ClassVar[str] = "[proposal] "

    text: str = Field(min_length=1, description="The rendered result without the prefix.")

    def wire(self) -> str:
        """The marked text the model reads."""
        return f"{self.PREFIX}{self.text}"

    @classmethod
    def parse(cls, text: str) -> ProposalMessage | None:
        """The proposal in a turn, or None when the assistant wrote it."""
        if not text.startswith(cls.PREFIX):
            return None
        body = text.removeprefix(cls.PREFIX).strip()
        return cls(text=body) if body else None
