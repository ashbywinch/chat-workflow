"""ProviderNotSupportedError."""

from __future__ import annotations

from .providererror import ProviderError


class ProviderNotSupportedError(ProviderError):
    """Requested provider is not supported."""

    pass
