"""The judge's verdicts, one per rule."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

from .rulefailed import RuleFailed
from .rulepassed import RulePassed

type RuleVerdict = Annotated[RulePassed | RuleFailed, Field(discriminator="verdict")]

__all__ = ["RuleVerdict", "RuleVerdicts"]



class RuleVerdicts(BaseModel):
    """The judge's verdicts, one per rule, in the order the rules were given."""

    verdicts: list[RuleVerdict] = Field(..., description="One verdict per rule, in order")

    def failures(self) -> list[RuleFailed]:
        """The failed verdicts; a pass is not actionable."""
        return [verdict for verdict in self.verdicts if isinstance(verdict, RuleFailed)]
