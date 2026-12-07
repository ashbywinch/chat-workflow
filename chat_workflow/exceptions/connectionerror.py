"""ConnectionError."""

from __future__ import annotations

from .apierror import APIError


class ConnectionError(APIError):
    """Network connection failed."""

    pass
