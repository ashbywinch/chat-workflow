"""TurnLimitExceededError."""

from __future__ import annotations

from .workflowsteperror import WorkflowStepError


class TurnLimitExceededError(WorkflowStepError):
    """Maximum conversation turns exceeded."""

    def __init__(self, max_turns: int):
        message = f"Maximum conversation turns ({max_turns}) reached"
        super().__init__(message)
