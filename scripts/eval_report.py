#!/usr/bin/env python3
"""Generate a human-readable time/cost report from the eval report files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Running a script puts its own directory on sys.path, not the repository root.
# The report classes live under `scripts`, so make the checkout importable the
# same way `python -m unittest` does.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_reporting import EvalReport  # noqa: E402 — follows the sys.path insert above


def main() -> None:
    """Group the report's tests by category, with subtotals and estimated cost."""
    parser = argparse.ArgumentParser(description="Generate eval time/cost report")
    parser.add_argument("--report-path", default="test-results",
                        help="Report file, or a directory of per-worker reports")
    parser.add_argument("--output", default="test-results/cost-report.txt",
                        help="Path to write the report")
    args = parser.parse_args()

    report_path = Path(args.report_path)
    report_paths = sorted(report_path.glob("eval-report*.txt")) if report_path.is_dir() else [report_path]
    if not any(path.exists() for path in report_paths):
        print(f"Report file not found: {report_path}")
        return

    report = EvalReport.from_report_files(path for path in report_paths if path.exists())
    if not report.entries:
        print(f"No eval entries found in {report_path}")
        return

    report.generate(Path(args.output))


if __name__ == "__main__":
    main()
