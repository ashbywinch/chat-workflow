"""Diagnostic: one pyrefly error record."""

from __future__ import annotations

from typing import TypedDict


class Diagnostic(TypedDict, total=False):
    """One pyrefly error — a record, not a bare dict.

    Fields may be absent for unlocated diagnostics; :meth:`PyreflyLock.error_key`
    normalizes them so keys compare and sort stably.
    """

    path: str
    line: int
    column: int
    name: str
    concise_description: str
