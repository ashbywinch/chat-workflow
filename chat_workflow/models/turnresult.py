"""The outcome of processing a single turn in a workflow step."""

from __future__ import annotations

from pydantic import BaseModel

__all__ = ["TurnResult"]


class TurnResult[TResult](BaseModel):
    """The outcome of processing a single turn in a workflow step."""

    result: TResult | None = None
    message: str | None = None
    is_complete: bool

    @classmethod
    def continuing(cls, message: str) -> TurnResult[TResult]:
        """The workflow should continue with another turn."""
        return cls(result=None, message=message, is_complete=False)

    @classmethod
    def success(cls, result: TResult) -> TurnResult[TResult]:
        """The workflow completed with a valid result; there is no message."""
        return cls(result=result, is_complete=True)

    @classmethod
    def failure(cls, message: str) -> TurnResult[TResult]:
        """The workflow failed with an error message."""
        return cls(result=None, message=message, is_complete=True)
