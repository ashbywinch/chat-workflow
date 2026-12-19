"""UserFeedback: the user's verdict on the session."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UserFeedback:
    """The user's verdict on the session."""

    success_judgement: bool
    feedback_text: str | None
