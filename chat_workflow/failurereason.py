"""FailureReason: the judged rule for a failure response's message."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import Field
from pydantic_ai.exceptions import ModelRetry

from .exceptions import ValidationError
from .mixins import LLMValidated
from .models import Failure

__all__ = ["FailureReason"]


class FailureReason(LLMValidated):
    """The reason a session gives when it cannot produce a result."""

    _validation_rules: ClassVar[list[str]] = [
        "The message attempts to explain why the session cannot produce a result: "
        "what is missing, refused, or impossible. A placeholder, a test, or a bare "
        "statement that it failed is not an attempt at an explanation."
    ]

    message: str = Field(min_length=1)

    @classmethod
    def validate_output(cls, output: Any) -> Any:
        """Judge a failure's reason; retry the output when it is not one."""
        if isinstance(output, Failure):
            try:
                cls(message=output.message)
            except ValidationError as exc:
                raise ModelRetry(str(exc)) from exc
        return output
