"""APIError."""

from __future__ import annotations

from .chatworkflowerror import ChatWorkflowError


class APIError(ChatWorkflowError):
    """External API errors."""

    pass
