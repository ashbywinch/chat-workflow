"""Charge one session turn for every model request."""

from __future__ import annotations

from typing import Any, override

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from ..turn_budget import TurnBudget

__all__ = ["SessionBudget"]


class SessionBudget(AbstractCapability[Any]):
    """Charge one session turn for every model request.

    The session budget is the only limit: a tool round or an output retry is a
    request like any other, so a model that never concludes ends when the
    session's turns are spent.
    """

    def __init__(self, budget: TurnBudget) -> None:
        self._budget: TurnBudget = budget

    @override
    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self._budget.take()
        return request_context
