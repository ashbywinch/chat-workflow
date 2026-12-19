"""DetachedConversation: a conversation made beside a session's one transcript."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage

__all__ = ["DetachedConversation"]


@dataclass
class DetachedConversation:
    """A conversation made while a session ran, kept apart from its turns.

    The rule judge is a model call about a step's result, not a turn in the
    user's conversation. It owns its message list — the same PydanticAI
    messages a session holds — and the record renders it as its own block.
    Keeping it beside, not inside, ``SessionLog.messages`` is what stops the
    judge's prompt from being replayed to the user or judged as a turn.
    """

    label: str
    messages: list[ModelMessage] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    duration_s: float | None = None
    usage: RunUsage = field(default_factory=RunUsage)
