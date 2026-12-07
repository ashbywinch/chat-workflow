"""InvalidResponseError."""

from __future__ import annotations

from .modelerror import ModelError


class InvalidResponseError(ModelError):
    """LLM returned invalid response format."""

    pass
