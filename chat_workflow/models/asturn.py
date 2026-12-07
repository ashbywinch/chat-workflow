"""Turn the flat wire answer into the three-shape turn the loop uses."""

from __future__ import annotations

from .agentanswer import AgentAnswer
from .continueturn import Continue
from .failure import Failure
from .success import Success

__all__ = ["as_turn"]


def as_turn[TResult](answer: AgentAnswer[TResult]) -> Continue | Success[TResult] | Failure:
    """Turn the flat wire answer into the three-shape turn the loop uses."""
    return answer.to_turn()
