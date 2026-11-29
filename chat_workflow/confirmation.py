"""Confirmation follows the draft, not the other way round.

The proposal is shown; the user answers with one of two shapes: yes, or no and
why. A yes accepts the draft without another model turn. A no puts the reason
in the step's conversation, so the step corrects the draft as it would any
other user turn — it may ask a follow-up, and it is bounded by the session's
turn budget. A changed draft is a new proposal, shown once more.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from .models import Yes
from .session import UserIO

__all__ = ["ConfirmationOptions", "ConfirmationSession", "confirm_draft"]

T = TypeVar("T")


@dataclass(frozen=True)
class ConfirmationOptions:
    """The initial proposal and the correction budget for one confirmation."""

    proposal: Any = None
    changed: bool = False
    note: str | None = None
    max_changes: int = 2


class ConfirmationSession(Protocol):
    """What a confirmation needs from a session: the user channel and a proposal."""

    io: UserIO

    def propose(
        self,
        result: Any,
        *,
        changed: bool = False,
        note: str | None = None,
        ask: bool = True,
    ) -> None: ...


def confirm_draft(
    *,
    session: ConfirmationSession,
    draft: T,
    step: Callable[..., T],
    options: ConfirmationOptions | None = None,
) -> T:
    """Show the draft, ask yes/no, and run the step only on a rejection."""
    options = options or ConfirmationOptions()
    current = draft
    shown = draft if options.proposal is None else options.proposal
    for attempt in range(options.max_changes + 1):
        session.propose(
            shown if attempt == 0 else current,
            changed=options.changed if attempt == 0 else True,
            note=options.note if attempt == 0 else None,
            ask=False,
        )
        answer = session.io.confirm("Is this right?")
        if isinstance(answer, Yes):
            return current
        if attempt == options.max_changes:
            return current
        # The rejection reason is now the last user turn in the session; the
        # step continues from it like any other chat-on step.
        current = step(draft=current, session=session)
    return current
