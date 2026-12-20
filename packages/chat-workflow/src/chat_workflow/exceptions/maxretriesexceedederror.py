"""MaxRetriesExceededError."""

from __future__ import annotations

from .modelerror import ModelError


class MaxRetriesExceededError(ModelError):
    """Maximum retries exceeded for LLM call."""

    def __init__(self, max_retries: int, reason: str = ""):
        message = f"Maximum retries ({max_retries}) exceeded for LLM call"
        if reason:
            message = f"{message}: {reason}"
        super().__init__(message)
        self.reason: str = reason
