"""ConfirmationContext: the step's own confirmation dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from .confirmationio import ConfirmationIO


@dataclass(frozen=True)
class ConfirmationContext:
    """The step's own confirmation dependencies.

    The step owns this; it is not the session's policy. The channel and the
    accepted-draft store belong to the step's conversation, not to its caller.
    """

    # The instruction that gives the `Confirmation` type its meaning. A model
    # playing the user answers the type, not the prose: yes means accept, no
    # means a specific change. It travels with the confirmation contract so a
    # caller does not have to restate it.
    INSTRUCTIONS: ClassVar[str] = (
        "## Answering the confirmation\n"
        "The assistant has shown a proposal and asks you to accept it. Answer "
        "kind='yes' if you accept it. Answer kind='no' only if you want a "
        "specific change, and make the reason name that change. Do not answer "
        "kind='no' while saying the proposal is correct."
    )

    io: ConfirmationIO
    confirmed: dict[str, str]
    key: str
    result_type: Any
