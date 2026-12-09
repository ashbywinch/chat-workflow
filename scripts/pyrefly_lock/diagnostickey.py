"""DiagnosticKey: the comparison key for one pyrefly diagnostic."""

from __future__ import annotations

from typing import NamedTuple


class DiagnosticKey(NamedTuple):
    """The comparison key for one diagnostic — path, line, column, name."""

    path: str
    line: int
    column: int
    name: str
