"""AuthenticationError."""

from __future__ import annotations

from .apierror import APIError


class AuthenticationError(APIError):
    """API authentication failed."""

    pass
