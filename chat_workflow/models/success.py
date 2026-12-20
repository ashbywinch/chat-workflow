"""The finished object; the step is complete."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .agentintent import AgentIntent

__all__ = ["Success"]


class Success[TResult](BaseModel):
    """The finished object; the step is complete."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[AgentIntent.SUCCESS]
    result: TResult = Field(description="The complete object the caller asked for.")

    @classmethod
    def from_result(cls, result: TResult | None) -> Success[TResult]:
        """Build a success from the answer's result, which must be present."""
        if result is None:
            raise ValueError("A success must carry `result`; the caller needs the object.")
        return cls(intent=AgentIntent.SUCCESS, result=result)
