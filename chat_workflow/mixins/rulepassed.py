"""The judge's pass verdict."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RulePassed"]



class RulePassed(BaseModel):
    """The judge's verdict that the data satisfies one rule."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(..., min_length=1, description="The rule text, copied exactly")
    reasoning: str = Field(
        ...,
        min_length=1,
        description=(
            "Why the evidence supports the verdict. This is the judge's own argument, kept apart from the quote."
        ),
    )
    verdict: Literal["pass"] = Field(description="The data satisfies the rule")
    evidence: str = Field(
        ...,
        min_length=1,
        description="The exact quote from the data that shows the rule holds",
    )
