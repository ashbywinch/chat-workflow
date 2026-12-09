"""Continue the conversation; the answer is not ready this turn."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .agentintent import AgentIntent

__all__ = ["Continue"]


# lucidlint: ignore class-module `continue` is a Python keyword and cannot be a module name
class Continue(BaseModel):
    """Continue the conversation; the answer is not ready this turn."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[AgentIntent.CONTINUE]
    message: str = Field(
        default="",
        description="The statement for the user. Do not ask a question here.",
    )
    question: str | None = Field(
        default=None,
        description=(
            "Exactly one question for the user, if you ask one. Leave it empty "
            "when this turn only answers."
        ),
    )

    @model_validator(mode="after")
    def _carries_words(self):
        if not self.message and not self.question:
            raise ValueError("A continue must carry a message or a question.")
        return self

    @property
    def text(self) -> str:
        """The user-facing text: the statement, then the one question."""
        if self.message and self.question:
            return f"{self.message}\n\n{self.question}"
        return self.message or self.question or ""
