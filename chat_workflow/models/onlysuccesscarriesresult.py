"""A continue or failure has no result; ignore one the model sends."""

from __future__ import annotations

from pydantic import model_validator

from .agentintent import AgentIntent

__all__ = ["OnlySuccessCarriesResult"]


class OnlySuccessCarriesResult:  # lucidlint: ignore static-husk a Pydantic validator mixin has no state
    """A continue or failure has no result; ignore one the model sends.

    The wire answer is one flat object, so ``result`` exists on every intent.
    A model that fills it while asking a question is still asking a question;
    validating a partial result against the artifact would reject the turn and
    spend a retry on a shape the protocol already ignores.
    """

    @model_validator(mode="before")
    @classmethod
    def _only_success_carries_result(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        if data.get("intent") in (AgentIntent.CONTINUE, AgentIntent.FAILURE):
            return {**data, "result": None}
        return data
