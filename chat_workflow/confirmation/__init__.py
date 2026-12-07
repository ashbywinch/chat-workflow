"""A result is shown, accepted, or corrected in the conversation that made it.

The confirmation is not a second step. It happens inside the atomic step's turn
loop: the result is rendered as the assistant's proposal, the user answers with
a typed yes or no, and a no puts the reason and one framework instruction into
the same conversation before the loop takes its next turn. The step's own brief
and rules stay in force; the confirmation adds no second brief to read.
"""

from __future__ import annotations

from .confirmationcontext import ConfirmationContext
from .confirmationio import ConfirmationIO
from .confirmationpolicy import ConfirmationPolicy
from .confirms import confirms
from .proposeandconfirm import confirmation_policy

__all__ = [
    "ConfirmationContext",
    "ConfirmationIO",
    "ConfirmationPolicy",
    "confirmation_policy",
    "confirms",
]
