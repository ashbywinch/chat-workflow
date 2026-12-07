"""ProviderNotFoundError."""

from __future__ import annotations

from .providererror import ProviderError


class ProviderNotFoundError(ProviderError):
    """Provider module not found."""

    pass
