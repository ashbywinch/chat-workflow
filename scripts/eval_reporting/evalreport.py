"""EvalReport: the grouped time and cost report for one eval run."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .evalentry import EvalEntry
from .groupedentries import GroupedEntries


class EvalReport:
    """Every eval entry of a run, grouped into the report's sections."""

    RULE_WIDTH = 80  # a full-width banner rule, in characters
    HEADER_COLUMN_RULES = (48, 7, 11, 11, 11, 10)  # dashes under each column
    GROUP_RULE = 70  # a group's subtotal rule, in characters
    SECONDS_PER_MINUTE = 60

    def __init__(self, entries: list[EvalEntry]) -> None:
        self.entries: list[EvalEntry] = entries
        self.groups: GroupedEntries = GroupedEntries.from_entries(entries)

    @classmethod
    def from_report_files(cls, report_paths: Iterable[Path]) -> EvalReport:
        """Parse every worker's report, keeping the last entry per test (retries)."""
        entries: dict[str, EvalEntry] = {}
        for report_path in report_paths:
            for line in report_path.read_text().splitlines():
                entry = EvalEntry.from_line(line)
                if entry is not None:
                    entries[entry.test_name] = entry
        return cls(list(entries.values()))

    @classmethod
    def from_report_file(cls, report_path: Path) -> EvalReport:
        """Parse one report file, keeping the last entry per test (retries)."""
        return cls.from_report_files([report_path])

    def _banner(self, lines: list[str], title: str) -> None:
        """Append a full-width title banner to *lines*."""
        rule = "=" * self.RULE_WIDTH
        lines.extend((rule, title, rule))

    @staticmethod
    def _header_line() -> str:
        """Column headings for the per-test rows."""
        return (
            f"  {'Test':<50} {'Time(s)':>7} {'Agent(tok)':>11} {'Judge(tok)':>11} "
            f"{'Total(tok)':>11} {'Cost($)':>10}"
        )

    def _dash_line(self) -> str:
        """Dashes under each heading in :meth:`_header_line`."""
        rules = " ".join("-" * width for width in self.HEADER_COLUMN_RULES)
        return f"  {rules}"

    @staticmethod
    def _cost(tokens: int) -> float:
        """Blended dollar cost of *tokens*."""
        return (tokens / EvalEntry.TOKENS_PER_MILLION) * EvalEntry.BLENDED_PER_MILLION

    def _group_section(self, group_name: str) -> list[str]:
        """The heading, test rows and subtotal for one group."""
        group_entries = self.groups[group_name]
        total_s = sum(e.duration_s for e in group_entries)
        agent_tok = sum(e.agent_tok for e in group_entries)
        judge_tok = sum(e.judge_tok for e in group_entries)
        total_tok = sum(e.total_tok for e in group_entries)
        return [
            f"  ── {group_name} ──",
            *(e.line() for e in sorted(group_entries, key=lambda x: x.test_name)),
            f"  {'─' * self.GROUP_RULE}",
            f"  {'Group total':<50} {total_s:>6.0f}s {agent_tok:>10,} "
            f"{judge_tok:>10,} {total_tok:>10,}  ${self._cost(total_tok):.4f}",
            "",
        ]

    def generate(self, output_path: Path | None = None) -> str:
        """Build a human-readable report with groups and subtotals."""
        lines: list[str] = []
        self._banner(lines, "EVAL TIME & COST REPORT")
        lines.extend(("", self._header_line(), self._dash_line(), ""))
        lines.extend(
            line
            for name in sorted(self.groups)
            for line in self._group_section(name)
        )

        grand_total_s = sum(e.duration_s for e in self.entries)
        grand_agent_tok = sum(e.agent_tok for e in self.entries)
        grand_judge_tok = sum(e.judge_tok for e in self.entries)
        grand_total_tok = sum(e.total_tok for e in self.entries)

        self._banner(lines, "GRAND TOTALS")
        lines.append(
            f"  Total time:       {grand_total_s:.0f}s "
            f"({grand_total_s / self.SECONDS_PER_MINUTE:.1f} min)"
        )
        lines.append(f"  Agent tokens:     {grand_agent_tok:>10,}")
        lines.append(f"  Judge tokens:     {grand_judge_tok:>10,}")
        lines.append(f"  Total tokens:     {grand_total_tok:>10,}")
        lines.append(f"  Estimated cost:   ${self._cost(grand_total_tok):.4f}")
        lines.append(
            f"  (at ${EvalEntry.BLENDED_PER_MILLION:.2f}/1M tokens blended rate)"
        )
        lines.append("")
        lines.append(f"  Tests included:   {len(self.entries)}")
        lines.append(f"  Groups:           {len(self.groups)}")
        lines.append("")

        report = "\n".join(lines)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(report)
            print(f"Report written to {output_path}")

        return report
