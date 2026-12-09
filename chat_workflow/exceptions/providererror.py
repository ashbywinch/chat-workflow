"""ProviderError."""

from __future__ import annotations

from .chatworkflowerror import ChatWorkflowError


class ProviderError(ChatWorkflowError):
    """LLM provider-related errors."""

    pass
