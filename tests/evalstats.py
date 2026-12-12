"""The current eval's token count, and the per-worker report writer.

The ``@timeout`` decorator owns the test's duration and name; the harness
records the tokens the test spent through a contextvar. One report line per
test is written in the decorator's ``finally``, so a failure or timeout still
reports what was spent.
"""

from __future__ import annotations

import os
from contextvars import ContextVar, Token
from pathlib import Path

from scripts.eval_reporting import EvalEntry

__all__ = [
    "begin_eval",
    "end_eval",
    "record_eval_judge_tokens",
    "record_eval_tokens",
    "write_eval_entry",
]

_TOKENS: ContextVar[int] = ContextVar("eval_agent_tokens", default=0)
_JUDGE_TOKENS: ContextVar[int] = ContextVar("eval_judge_tokens", default=0)


def begin_eval() -> tuple[Token[int], Token[int]]:
    """Start a test's token counts at zero and return their reset tokens."""
    return _TOKENS.set(0), _JUDGE_TOKENS.set(0)


def end_eval(tokens: tuple[Token[int], Token[int]]) -> None:
    """Restore the token counts that were current before the test."""
    agent, judge = tokens
    _TOKENS.reset(agent)
    _JUDGE_TOKENS.reset(judge)


def record_eval_tokens(tokens: int) -> None:
    """Add the agent tokens the current eval spent, across every model call."""
    _TOKENS.set(_TOKENS.get() + tokens)


def record_eval_judge_tokens(tokens: int) -> None:
    """Add the judge tokens the current eval spent, across every judge call."""
    _JUDGE_TOKENS.set(_JUDGE_TOKENS.get() + tokens)


def write_eval_entry(*, test_name: str, duration_s: float) -> None:
    """Append the current test's line to its worker's report, when enabled."""
    if not os.environ.get("CHAT_WORKFLOW_EVAL_REPORT"):
        return
    entry = EvalEntry.record(
        test_name=test_name,
        duration_s=duration_s,
        agent_tok=_TOKENS.get(),
        judge_tok=_JUDGE_TOKENS.get(),
    )
    report_dir = Path("test-results")
    report_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (report_dir / f"eval-report-{os.getpid()}.txt").open("a") as fh:
            fh.write(entry.to_line() + "\n")
    except OSError as exc:
        print(f"  [report] could not write eval stats: {exc}")
