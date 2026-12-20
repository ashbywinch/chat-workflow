"""SessionRecord: one session's transcript and outcome, ready to store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import ModelMessage


@dataclass(frozen=True)
class SessionRecord:
    """One session's transcript and outcome, ready to store."""

    messages: Sequence[ModelMessage]
    criteria: dict[str, Any] | None
    success_judgement: bool
    feedback_text: str | None
    model: str
    turn_count: int
    context: str
