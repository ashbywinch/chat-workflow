"""GroupedEntries: report group name to the report entries in it."""

from __future__ import annotations

from itertools import groupby

from .evalentry import EvalEntry
from .testgroups import TestGroups


class GroupedEntries(dict[str, list[EvalEntry]]):
    """Report group name -> the entries that fall in it."""

    @classmethod
    def from_entries(cls, entries: list[EvalEntry]) -> GroupedEntries:
        """Entries bucketed by the report group their name selects."""
        groups = TestGroups()
        keyed = sorted(
            ((groups.for_test(entry.test_name), entry) for entry in entries),
            key=lambda pair: pair[0],
        )
        return cls(
            {
                name: [entry for _, entry in bucket]
                for name, bucket in groupby(keyed, key=lambda pair: pair[0])
            }
        )
