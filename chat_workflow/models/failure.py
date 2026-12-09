"""The result cannot be produced; stop and say why."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .agentintent import AgentIntent

__all__ = ["Failure"]


class Failure(BaseModel):
    """The result cannot be produced; stop and say why."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[AgentIntent.FAILURE]
    message: str = Field(min_length=1, description="Why the result cannot be produced.")

    @classmethod
    def from_message(cls, message: str | None) -> Failure:
        """Build a failure from the answer's message, which must be present."""
        if message is None:
            raise ValueError("A failure must carry its reason.")
        return cls(intent=AgentIntent.FAILURE, message=message)
