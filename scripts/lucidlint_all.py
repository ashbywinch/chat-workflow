"""Run lucidlint over every Python file and fail on any finding.

The installed CLI's ``--repo`` mode does not walk this tree, so the gate runs
the per-file mode that does. Warnings fail too: the scan is the standard, not a
suggestion, until the debt is paid.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


class LintScope:
    """The tree the gate walks, and how it invokes the scanner."""

    ROOT = Path(__file__).resolve().parent.parent
    BINARY = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / ".venv/bin/lucidlint")
    SOURCE_DIRS = ("chat_workflow", "workflows", "tests", "scripts", "chat_workflow_cli")
    SKIP_PARTS = {"__pycache__", ".venv", ".sisyphus", "test-results", ".pytest_cache"}

    def files(self) -> list[Path]:
        """Every Python file in the source dirs, minus the skipped parts."""
        return [
            path
            for directory in self.SOURCE_DIRS
            for path in sorted((self.ROOT / directory).rglob("*.py"))
            if self.SKIP_PARTS.isdisjoint(path.parts)
        ]

    def _report_for(self, path: Path) -> dict | None:  # lucidlint: ignore record-shape the scanner JSON is its contract
        result = subprocess.run(
            [self.BINARY, "--file", str(path.relative_to(self.ROOT)), "--json"],
            cwd=self.ROOT,
            capture_output=True,
            text=True,
        )
        # The CLI prints a human summary line before the JSON report when a
        # file has actions; the report itself starts at the first brace.
        start = result.stdout.find("{")
        try:
            return json.loads(result.stdout[start:]) if start >= 0 else {}
        except json.JSONDecodeError:
            print(f"{path}: lucidlint did not return JSON", file=sys.stderr)
            print(result.stdout[:500], file=sys.stderr)
            print(result.stderr[:500], file=sys.stderr)
            return None

    def run(self) -> int:
        findings: list[tuple[str, str, int, str, str]] = []
        for path in self.files():
            report = self._report_for(path)
            if report is None:
                return 2
            findings.extend(
                (
                    finding.get("severity", "?"),
                    finding.get("kind", "?"),
                    finding.get("line", 0),
                    str(path.relative_to(self.ROOT)),
                    finding.get("message", ""),
                )
                for finding in report.get("actions", report.get("findings", []))
            )

        if not findings:
            print("lucidlint: clean")
            return 0

        print(f"lucidlint: {len(findings)} finding(s)")
        for severity, kind, line, path, message in findings:
            print(f"  {severity:4} {kind:14} {path}:{line}  {message}")
        return 1


def main() -> int:
    """Run the gate and return its exit code."""
    return LintScope().run()


if __name__ == "__main__":
    raise SystemExit(main())
