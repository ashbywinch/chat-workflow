"""Participants."""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["Participants"]


class Participants(NamedTuple):
    """The aliases a diagram declared, and their declaration lines."""

    components: dict[str, str]
    inputs: dict[str, str]
    consumers: dict[str, str]
    lines: list[str]
