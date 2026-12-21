"""WorkflowStepFailedError."""

from __future__ import annotations

from typing import Any

from .workflowsteperror import WorkflowStepError


class WorkflowStepFailedError(WorkflowStepError):
    """The workflow step could not produce its result."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.messages: list[Any] | None = None
