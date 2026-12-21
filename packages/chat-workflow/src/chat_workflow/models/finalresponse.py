"""The turn shapes for the last turn: no continue, so no question."""

from __future__ import annotations

from .success import Success

__all__ = ["FinalResponse"]

type FinalResponse[TResult] = Success[TResult]
