"""APIKeyError."""

from __future__ import annotations

from .configurationerror import ConfigurationError


class APIKeyError(ConfigurationError):
    """Missing or invalid API key."""

    pass
