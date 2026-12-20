"""The conversation criteria a step's conversation is judged against."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from .mixins import LLMValidated
from .models.conversationcriterion import ConversationCriterion

__all__ = ["ConversationChecklist"]


class ConversationChecklist(LLMValidated):
    """The criteria the judge applies to one conversation.

    The object rule is the criterion about the criteria: each description must
    be a pass/fail condition, not an instruction. The catalogue is import-time
    data, so construction skips the judge; the eval enables it on a subclass.
    """

    _skip_llm_validation: ClassVar[bool] = True
    _validation_rules: ClassVar[list[str]] = [
        "Each rule in `rules` states a condition that can be evaluated from the "
        "conversation trace — the turns and the step's inputs — not an instruction. "
        "A condition is declarative ('The assistant explains…'); an instruction "
        "is an imperative ('Explain…')."
    ]

    rules: list[ConversationCriterion] = Field(default_factory=list)
