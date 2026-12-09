"""Render a stored transcript: ``python -m chat_workflow.transcript <record> --view delivered``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .recordview import render_record
from .transcriptview import TranscriptView


def main() -> int:
    """Print the record's transcript in the requested view."""
    parser = argparse.ArgumentParser(description="Render a stored eval transcript.")
    parser.add_argument("record", type=Path, help="the record JSON written on a failure")
    parser.add_argument(
        "--view",
        choices=[view.value for view in TranscriptView],
        default=TranscriptView.DELIVERED.value,
    )
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    print(render_record(record, TranscriptView(args.view)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
