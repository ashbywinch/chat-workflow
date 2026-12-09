"""ConfirmationIO: the step's channel for showing a proposal and reading the answer."""

from __future__ import annotations

from typing import Protocol

from ..models import Confirmation


class ConfirmationIO(Protocol):
    """The step's own channel for showing a proposal and reading the answer."""

    def display(self, message: str) -> None: ...

    def confirm(self) -> Confirmation: ...
