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

    # Written once per test by the @timeout decorator in tests/conftest.py.
    # The agent/judge groups are optional so lines from older runs still parse.
    LINE = re.compile(
        r"^\s+\[(?P<name>.+?)\]\s+(?P<seconds>[\d.]+)s\s+"
        r"(?:(?P<agent>\d+)\s+agent\s+(?P<judge>\d+)\s+judge\s+)?"
        r"(?P<total>\d+)\s+tok"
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

    def to_line(self) -> str:
        """The stored form the report readers parse."""
        return (
            f"  [{self.test_name}] {self.duration_s:.0f}s "
            f"{self.agent_tok} agent {self.judge_tok} judge {self.total_tok} tok"
        )

    @classmethod
    def record(
        cls,
        *,
        test_name: str,
        duration_s: float,
        agent_tok: int,
        judge_tok: int = 0,
    ) -> EvalEntry:
        """One test's entry, with its total derived from the two counts."""
        return cls(
            test_name=test_name,
            duration_s=duration_s,
            agent_tok=agent_tok,
            judge_tok=judge_tok,
            total_tok=agent_tok + judge_tok,
        )

    @classmethod
    def from_line(cls, line: str) -> EvalEntry | None:
        """The entry a report line records, or None when it records none."""
        match = cls.LINE.match(line)
        if not match:
            return None
        total = int(match.group("total"))
        agent = int(match.group("agent")) if match.group("agent") is not None else total
        judge = int(match.group("judge")) if match.group("judge") is not None else 0
        return cls(
            test_name=match.group("name"),
            duration_s=float(match.group("seconds")),
            agent_tok=agent,
            judge_tok=judge,
            total_tok=total,
        )
