"""A response that was replaced because it carried nothing usable."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http import HTTPStatus

from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

__all__ = ["Resend", "is_malformed_response"]

# The gateway answers "I could not get a response from the provider" with an
# HTTP 400 and its own code (measured: 2005), not a 5xx. The request is sound;
# the upstream failed, so the call is transport-retried like a 503. A 400 with
# any other body is the request's fault and is raised unchanged.
_UPSTREAM_FAILURE_CODES = frozenset({2005})


# The module-level name is also the one callers imported before the split.
def is_malformed_response(exc: ModelAPIError) -> bool:
    """The provider returned a body that is not the JSON it promised.

    A gateway error page or a truncated body arrives as a decode failure after
    a successful HTTP status, so the SDK's status-based retry does not fire.
    Resending is safe: the request never reached the model.
    """
    return isinstance(exc.__cause__, json.JSONDecodeError) or ("failed to decode response as json" in str(exc).lower())


@dataclass(frozen=True)
class Resend:
    """A response that was replaced because it carried nothing usable.

    Not a turn and not a correction: it never reaches the transcript or the
    model. It is kept so a diagnosis can tell "the model said nothing twice"
    from "the model answered once, badly".
    """

    cause: str
    finish_reason: str | None

    @classmethod
    def is_transport_failure(cls, exc: ModelAPIError) -> bool:
        """Whether the failed call is a transport failure worth resending."""
        if isinstance(exc, ModelHTTPError):
            return cls.is_upstream_failure(exc)
        return is_malformed_response(exc)

    @staticmethod
    def is_upstream_failure(exc: ModelHTTPError) -> bool:
        """Whether a rejected request is really the gateway's upstream failing."""
        if exc.status_code != HTTPStatus.BAD_REQUEST:
            return False
        failure_text = "failed to get response from provider"
        body = exc.body
        entries = body if isinstance(body, list) else [body]
        for entry in entries:
            if isinstance(entry, dict):
                if entry.get("code") in _UPSTREAM_FAILURE_CODES:
                    return True
                if failure_text in str(entry.get("message", "")).lower():
                    return True
            elif failure_text in str(entry).lower():
                return True
        return False
