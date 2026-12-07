"""The wire answer: one flat object, the shape the protocol describes."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agentintent import AgentIntent
from .carriesresult import CarriesResult
from .continueturn import Continue
from .failure import Failure
from .messagebelongs import MessageBelongs
from .onlysuccesscarriesresult import OnlySuccessCarriesResult
from .success import Success

__all__ = ["AgentAnswer"]


class AgentAnswer[TResult](CarriesResult, MessageBelongs, OnlySuccessCarriesResult, BaseModel):
    """The wire answer: one flat object, the shape the protocol describes.

    A union output type makes PydanticAI wrap the answer under ``response``,
    while the prompt speaks of a top-level ``intent``. The model follows the
    prose and the wrapper is missing, so every call burns retries on a shape
    nobody asked for. This model *is* the protocol: the tool schema and the
    prompt describe the same object, and the three turn shapes are made here,
    once, from it.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the tool that carries a step's answer. The endpoint enforces
    # a tool's schema where it ignores `response_format`, so the answer is a call.
    TOOL_NAME: ClassVar[str] = "answer"

    intent: AgentIntent = Field(
        description="continue while another turn is needed; success with the result; failure if it cannot be produced."
    )
    message: str | None = Field(
        default=None,
        description="The statement on a continue, or the reason on a failure. "
        "A statement only: do not ask a question here; put the question in "
        "`question`. A success carries its result and no message.",
    )
    question: str | None = Field(
        default=None,
        description="Exactly one question for the user, if you ask one: one "
        "thing you want to know. Do not ask a confirmation and another "
        "question, two things joined by 'and', or a list of questions; wait "
        "for the reply before asking the next question. Leave it empty when "
        "this turn only answers. Put statements in `message`. A success or "
        "failure carries no question.",
    )
    result: TResult | None = Field(
        default=None,
        description="The complete object, on a success; absent otherwise.",
    )

    @field_validator("message", "question", mode="before")
    @classmethod
    def _blank_is_absent(cls, value: object) -> object:
        """Trim a string field; a whitespace-only placeholder is absent, not a value."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    def to_turn(self) -> Continue | Success[TResult] | Failure:
        """Turn the flat wire answer into the three-shape turn the loop uses."""
        if self.intent is AgentIntent.CONTINUE:
            if not self.message and not self.question:
                raise ValueError("A continue must carry `message`, `question`, or both.")
            return Continue(
                intent=AgentIntent.CONTINUE,
                message=self.message or "",
                question=self.question,
            )
        if self.intent is AgentIntent.SUCCESS:
            return Success.from_result(self.result)
        return Failure.from_message(self.message)
