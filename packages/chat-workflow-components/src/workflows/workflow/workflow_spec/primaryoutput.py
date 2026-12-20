"""PrimaryOutput."""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["PrimaryOutput"]


class PrimaryOutput(NamedTuple):
    """The output the final arrow carries, and its consumer."""

    name: str
    consumer: str
