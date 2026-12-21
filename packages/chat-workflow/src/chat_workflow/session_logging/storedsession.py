"""StoredSession: the JSON document written to disk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .userfeedback import UserFeedback


@dataclass(frozen=True)
class StoredSession:
    """The JSON document written to disk."""

    timestamp: str
    model: str
    turn_count: int
    context: str
    messages: Any
    criteria: dict[str, Any] | None
    user_feedback: UserFeedback
