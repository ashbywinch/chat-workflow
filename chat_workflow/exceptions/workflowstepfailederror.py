"""WorkflowStepFailedError."""

from __future__ import annotations

from typing import Any

from .workflowsteperror import WorkflowStepError


class WorkflowStepFailedError(WorkflowStepError):
    """LLM indicated the workflow step should fail."""

    def __init__(self, reason: str):
        message = f"LLM indicated failure: {reason}"
        super().__init__(message)
        self.messages: list[Any] | None = None
