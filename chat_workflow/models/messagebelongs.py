"""A success carries its result; a continue carries its one question."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import model_validator

from .agentintent import AgentIntent

__all__ = ["MessageBelongs"]


class MessageBelongs:
    """A success carries its result; a continue carries its one question."""

    if TYPE_CHECKING:
        intent: Any
        message: Any

    _SUCCESS_HAS_NO_MESSAGE: ClassVar[str] = (
        "A success carries its result and no message or question. If you need to "
        "answer the user's last question, return a continue with the answer in "
        "`message`; `question` is optional. Finish on a later turn."
    )
    _CONTINUE_NEEDS_WORDS: ClassVar[str] = "A continue must carry `message`, `question`, or both."
    _TURN_NEEDS_A_MESSAGE: ClassVar[str] = "A failure must say why the result cannot be produced."
    _FAILURE_HAS_NO_QUESTION: ClassVar[str] = "A failure carries no question."

    @model_validator(mode="after")
    def _a_message_belongs_to_the_turn(self):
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
