"""The one turn budget a session shares across its steps.

``max_turns`` is a runaway guard for the whole session, not a per-step
allowance. Every model request takes from this counter — including tool rounds
and output retries — and when it is exhausted the request raises
:class:`~chat_workflow.exceptions.TurnLimitExceededError`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .exceptions import TurnLimitExceededError

# lucidlint: ignore-file global-state this module is the session-budget catalogue; callers import the default
__all__ = ["DEFAULT_SESSION_MAX_TURNS", "TurnBudget"]

# The framework's session-wide runaway guard. A caller (an eval, the CLI, or a
# host application) can replace it; a step cannot.
DEFAULT_SESSION_MAX_TURNS = 100


@dataclass
class TurnBudget:
    """A session-wide model-turn budget.

    ``None`` means no bound. The counter is shared by every session in the
    tree, so a composite cannot reset or multiply it by calling more steps.
    """

    max_turns: int | None
    turn_count: int = 0

    @property
    def exhausted(self) -> bool:
        return self.max_turns is not None and self.turn_count >= self.max_turns

    @property
    def at_last_turn(self) -> bool:
        """True when the next request is the last one allowed."""
        return self.max_turns is not None and self.turn_count >= self.max_turns - 1

    def take(self) -> bool:
        """Consume one turn; return True when it was the last allowed turn."""
        if self.max_turns is not None and self.turn_count >= self.max_turns:
            raise TurnLimitExceededError(self.max_turns)
        self.turn_count += 1
        return self.max_turns is not None and self.turn_count >= self.max_turns
