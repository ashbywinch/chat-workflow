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
        ...,
        min_length=1,
        description="The user-facing text: a statement and at most one question.",
    )

    @model_validator(mode="after")
    def _carries_words(self):
        if not self.message:
            raise ValueError("A continue must carry a message.")
        return self

    @property
    def text(self) -> str:
        """The user-facing text."""
        return self.message
