"""ConfirmationPolicy: what the turn loop needs to show a result and read the answer."""

from __future__ import annotations

from typing import Any, Protocol

from ..models import Confirmation


class ConfirmationPolicy(Protocol):
    """What the turn loop needs to show a result and read the answer."""

    def ask(self, result: Any) -> Confirmation: ...
