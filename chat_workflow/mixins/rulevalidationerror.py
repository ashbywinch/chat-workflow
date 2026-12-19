"""The structured failure raised when judged rules fail."""

from __future__ import annotations

from collections.abc import Sequence

from ..exceptions import ValidationError
from .ruleverdict import RuleVerdict

__all__ = ["RuleValidationError"]


class RuleValidationError(ValidationError):
    """One or more judged-rule failures, with the judge's reasoning and evidence.

    The verdicts stay structured on the exception; the message is a readable
    rendering of each failed rule for the correction prompt.
    """

    failures: list[RuleVerdict]

    def __init__(self, failures: Sequence[RuleVerdict]) -> None:
        self.failures = list(failures)
        if not self.failures or any(failure.verdict != "fail" for failure in self.failures):
            raise ValueError("RuleValidationError needs at least one failed verdict.")
        super().__init__(self._format())

    def _format(self) -> str:
        return "\n\n".join(
            f"Rule failed: {failure.rule}\n"
            f"Reasoning: {failure.reasoning}\n"
            f"Evidence: {failure.evidence}"
            for failure in self.failures
        )
