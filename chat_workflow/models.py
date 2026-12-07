"""Pydantic models for agent responses and workflow turn results."""

# lucidlint: ignore-file many-definitions the answer protocol is one wire vocabulary

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, ClassVar, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai.messages import UserPromptPart

__all__ = [
    "AgentAnswer",
    "AgentIntent",
    "AgentResponse",
    "Confirmation",
    "Continue",
    "Failure",
    "FinalAnswer",
    "FinalResponse",
    "FrameworkMessage",
    "No",
    "Success",
    "TextReply",
    "TurnResult",
    "Yes",
    "as_final",
    "as_turn",
]

TResult = TypeVar("TResult")


def _require_success_result(intent: AgentIntent, result: object, message: str) -> None:
    if intent is AgentIntent.SUCCESS and result is None:
        raise ValueError(message)


def _success_carries_its_result(self):
    _require_success_result(self.intent, self.result, self._RESULT_REQUIRED_MESSAGE)
    return self


class _CarriesResult:
    """A success answer must carry the object the step was asked for."""

    _RESULT_REQUIRED_MESSAGE: ClassVar[str] = (
        "A success must carry `result`: the complete object the step was asked for."
    )
    _a_success_carries_its_result = model_validator(mode="after")(_success_carries_its_result)


def _message_belongs_to_the_turn(self):
    question = getattr(self, "question", None)
    if self.intent is AgentIntent.SUCCESS:
        if self.message is not None or question is not None:
            raise ValueError(self._SUCCESS_HAS_NO_MESSAGE)
    elif self.intent is AgentIntent.CONTINUE:
        if not self.message and not question:
            raise ValueError(self._CONTINUE_NEEDS_WORDS)
    else:
        if not self.message:
            raise ValueError(self._TURN_NEEDS_A_MESSAGE)
        if question is not None:
            raise ValueError(self._FAILURE_HAS_NO_QUESTION)
    return self


class _MessageBelongs:
    """A success carries its result; a continue carries its one question."""

    _SUCCESS_HAS_NO_MESSAGE: ClassVar[str] = (
        "A success carries its result and no message or question. If you need to "
        "answer the user's last question, return a continue with the answer in "
        "`message`; `question` is optional. Finish on a later turn."
    )
    _CONTINUE_NEEDS_WORDS: ClassVar[str] = "A continue must carry `message`, `question`, or both."
    _TURN_NEEDS_A_MESSAGE: ClassVar[str] = "A failure must say why the result cannot be produced."
    _FAILURE_HAS_NO_QUESTION: ClassVar[str] = "A failure carries no question."
    _a_message_belongs_to_the_turn = model_validator(mode="after")(_message_belongs_to_the_turn)


class _OnlySuccessCarriesResult:  # lucidlint: ignore static-husk a Pydantic validator mixin has no state
    """A continue or failure has no result; ignore one the model sends.

    The wire answer is one flat object, so ``result`` exists on every intent.
    A model that fills it while asking a question is still asking a question;
    validating a partial result against the artifact would reject the turn and
    spend a retry on a shape the protocol already ignores.
    """

    @model_validator(mode="before")
    @classmethod
    def _only_success_carries_result(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        if data.get("intent") in (AgentIntent.CONTINUE, AgentIntent.FAILURE):
            return {**data, "result": None}
        return data


class AgentIntent(StrEnum):
    """What the agent wants the framework to do next."""

    CONTINUE = "continue"
    SUCCESS = "success"
    FAILURE = "failure"


class Yes(BaseModel):
    """The user accepts the draft."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["yes"] = "yes"


class No(BaseModel):
    """The user rejects the draft and says why."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["no"] = "no"
    reason: str = Field(min_length=1, description="Why the draft is not right.")


type Confirmation = Annotated[Yes | No, Field(discriminator="kind")]
"""The only two answers to a confirmation: yes, or no with a reason."""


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


class Success(BaseModel, Generic[TResult]):
    """The finished object; the step is complete."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[AgentIntent.SUCCESS]
    result: TResult = Field(description="The complete object the caller asked for.")


class Failure(BaseModel):
    """The result cannot be produced; stop and say why."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[AgentIntent.FAILURE]
    message: str = Field(min_length=1, description="Why the result cannot be produced.")


type AgentResponse[TResult] = Annotated[Continue | Success[TResult] | Failure, Field(discriminator="intent")]
"""The three turn shapes the loop switches on.

This union is *internal*. The model's tool schema is :class:`AgentAnswer` — one
flat object with ``intent``, an optional ``message`` and an optional
``result`` — because a union output type makes PydanticAI nest the answer under
``response`` while the prompt describes a top-level ``intent``. The model
follows the prose, the wrapper is missing, and retries are spent on a shape
nobody asked for. ``as_turn`` builds these three shapes from the flat answer.
"""

type FinalResponse[TResult] = Annotated[Success[TResult] | Failure, Field(discriminator="intent")]
"""The turn shapes for the last turn: no ``continue``, so no question.

The wire shape is :class:`FinalAnswer`, for the same reason.
"""


class AgentAnswer(_CarriesResult, _MessageBelongs, _OnlySuccessCarriesResult, BaseModel, Generic[TResult]):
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


class FinalAnswer(_CarriesResult, _MessageBelongs, _OnlySuccessCarriesResult, BaseModel, Generic[TResult]):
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


def _success_from_result(result: TResult | None) -> Success[TResult]:
    if result is None:
        raise ValueError("A success must carry `result`; the caller needs the object.")
    return Success(intent=AgentIntent.SUCCESS, result=result)


def _failure_from_message(message: str | None) -> Failure:
    if message is None:
        raise ValueError("A failure must carry its reason.")
    return Failure(intent=AgentIntent.FAILURE, message=message)


def as_turn(answer: AgentAnswer[TResult]) -> Continue | Success[TResult] | Failure:
    """Turn the flat wire answer into the three-shape turn the loop uses."""
    if answer.intent is AgentIntent.CONTINUE:
        if not answer.message and not answer.question:
            raise ValueError("A continue must carry `message`, `question`, or both.")
        return Continue(
            intent=AgentIntent.CONTINUE,
            message=answer.message or "",
            question=answer.question,
        )
    if answer.intent is AgentIntent.SUCCESS:
        return _success_from_result(answer.result)
    return _failure_from_message(answer.message)


def as_final(answer: FinalAnswer[TResult]) -> Success[TResult] | Failure:
    """Turn the flat final answer into a success or failure."""
    if answer.intent is AgentIntent.SUCCESS:
        return _success_from_result(answer.result)
    return _failure_from_message(answer.message)


class TextReply(BaseModel):
    """One piece of user-facing text, such as a greeting or a closing."""

    text: str = Field(
        min_length=1,
        description="The text to show the user.",
    )


class TurnResult(BaseModel, Generic[TResult]):
    """The outcome of processing a single turn in an workflow step."""

    result: TResult | None = None
    message: str | None = None
    is_complete: bool

    @classmethod
    def continuing(cls, message: str) -> TurnResult[TResult]:
        """The workflow should continue with another turn."""
        return cls(result=None, message=message, is_complete=False)

    @classmethod
    def success(cls, result: TResult) -> TurnResult[TResult]:
        """The workflow completed with a valid result; there is no message."""
        return cls(result=result, is_complete=True)

    @classmethod
    def failure(cls, message: str) -> TurnResult[TResult]:
        """The workflow failed with an error message."""
        return cls(result=None, message=message, is_complete=True)
