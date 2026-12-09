"""The judge's fail verdict."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RuleFailed"]



class RuleFailed(BaseModel):
    """The judge's verdict that the data does not satisfy one rule."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(..., min_length=1, description="The rule text, copied exactly")
    reasoning: str = Field(
        ...,
        min_length=1,
        description=(
            "Why the evidence supports the verdict. This is the judge's own argument, kept apart from the quote."
        ),
    )
    verdict: Literal["fail"] = Field(description="The data does not satisfy the rule")
    evidence: str = Field(
        ...,
        min_length=1,
        description="The exact quote from the data that shows it violates the rule",
    )
