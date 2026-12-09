"""EvalEntry: one eval's duration and token counts."""

from __future__ import annotations

import re
from typing import NamedTuple


class EvalEntry(NamedTuple):
    """One eval's time and token counts, and the report rows they produce."""

    test_name: str
    duration_s: float
    agent_tok: int
    judge_tok: int
    total_tok: int

    # Gemini 2.5 Flash Lite via OpenRouter: $0.10/1M input, $0.40/1M output,
    # blended to ~$0.20/1M for a mixed input/output run.
    BLENDED_PER_MILLION = 0.20
    TOKENS_PER_MILLION = 1_000_000

    # Written by the @timeout decorator in conftest.py: [name] 10s 11243 tok
    LINE = re.compile(
        r"^\s+\[(?P<name>.+?)\]\s+(?P<seconds>[\d.]+)s\s+(?P<tokens>\d+)\s+tok"
    )

    def cost(self) -> float:
        """Blended dollar cost of this entry's tokens."""
        return (self.total_tok / self.TOKENS_PER_MILLION) * self.BLENDED_PER_MILLION

    def line(self) -> str:
        """One test's time, token and cost row."""
        return (
            f"  {self.test_name:<50} {self.duration_s:>6.0f}s {self.agent_tok:>10,} "
            f"{self.judge_tok:>10,} {self.total_tok:>10,}  ${self.cost():.4f}"
        )

    @classmethod
    def from_line(cls, line: str) -> EvalEntry | None:
        """The entry a report line records, or None when it records none."""
        match = cls.LINE.match(line)
        if not match:
            return None
        tokens = int(match.group("tokens"))
        return cls(
            test_name=match.group("name"),
            duration_s=float(match.group("seconds")),
            agent_tok=tokens,
            judge_tok=0,
            total_tok=tokens,
        )
