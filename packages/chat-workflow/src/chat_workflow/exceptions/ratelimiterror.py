"""RateLimitError."""

from __future__ import annotations

from .apierror import APIError


class RateLimitError(APIError):
    """API rate limit exceeded."""

    pass
