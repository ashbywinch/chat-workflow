"""The last turn's wire answer: the result, or the reason it is impossible."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from .agentintent import AgentIntent
from .carriesresult import CarriesResult
from .failure import Failure
from .messagebelongs import MessageBelongs
from .onlysuccesscarriesresult import OnlySuccessCarriesResult
from .success import Success

__all__ = ["FinalAnswer"]


class FinalAnswer[TResult](CarriesResult, MessageBelongs, OnlySuccessCarriesResult, BaseModel):
    """The last turn's wire answer: the result, or the reason it is impossible."""

    _RESULT_REQUIRED_MESSAGE: ClassVar[str] = (
        "This is the final turn. A success must carry the complete result. "
        "There is no further turn to ask the user: apply the user's last "
        "correction, if any, and return the result you built from what they "
        "gave; return failure with the reason only if a required value cannot "
        "be produced."
    )
    _TURN_NEEDS_A_MESSAGE: ClassVar[str] = "A failure must say why the result cannot be produced."

    model_config = ConfigDict(extra="forbid")

    intent: Literal[AgentIntent.SUCCESS, AgentIntent.FAILURE]
    message: str | None = Field(
        default=None,
        description="The reason on a failure. A success carries its result and no message.",
    )
    result: TResult | None = Field(default=None)

    def to_final(self) -> Success[TResult] | Failure:
        """Turn the flat final answer into a success or failure."""
        if self.intent is AgentIntent.SUCCESS:
            return Success.from_result(self.result)
        return Failure.from_message(self.message)
