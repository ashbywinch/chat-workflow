"""The judge's verdict on one rule."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RuleVerdict"]


class RuleVerdict(BaseModel):
    """Whether the data satisfies one rule, with the judge's reasoning and quote."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(..., min_length=1, description="The rule text, copied exactly")
    reasoning: str = Field(
        ...,
        min_length=1,
        description=(
            "Why the evidence supports the verdict. This is the judge's own argument, kept apart from the quote."
        ),
    )
    verdict: Literal["pass", "fail"] = Field(description="Whether the data satisfies the rule")
    evidence: str = Field(
        ...,
        min_length=1,
        description=(
            "The exact quote from the data that shows the verdict holds; "
            "a fail quotes every violating field or entry"
        ),
    )
