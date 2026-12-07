"""A success answer must carry the object the step was asked for."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import model_validator

from .agentintent import AgentIntent

__all__ = ["CarriesResult"]


class CarriesResult:
    """A success answer must carry the object the step was asked for."""

    if TYPE_CHECKING:
        intent: Any
        result: Any

    _RESULT_REQUIRED_MESSAGE: ClassVar[str] = (
        "A success must carry `result`: the complete object the step was asked for."
    )

    @model_validator(mode="after")
    def _a_success_carries_its_result(self):
        if self.intent is AgentIntent.SUCCESS and self.result is None:
            raise ValueError(self._RESULT_REQUIRED_MESSAGE)
        return self
