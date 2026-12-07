"""Turn the flat final answer into a success or failure."""

from __future__ import annotations

from .failure import Failure
from .finalanswer import FinalAnswer
from .success import Success

__all__ = ["as_final"]


def as_final[TResult](answer: FinalAnswer[TResult]) -> Success[TResult] | Failure:
    """Turn the flat final answer into a success or failure."""
    return answer.to_final()
