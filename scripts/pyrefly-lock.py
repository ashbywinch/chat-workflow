#!/usr/bin/env python3
"""Pyrefly baseline LOCK — both-direction drift detection on top of pyrefly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Running a script puts its own directory on sys.path, not the repository root.
# The lock classes live under `scripts`, so make the checkout importable the
# same way `python -m unittest` does.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pyrefly_lock import PyreflyLock  # noqa: E402 — follows the sys.path insert above


def main() -> int:
    """Check the baseline in both directions, or refresh it from the code."""
    parser = argparse.ArgumentParser(
        description="Pyrefly baseline lock: fail on new errors and stale entries"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check", "update-baseline"):
        p = sub.add_parser(name)
        p.add_argument("--baseline", type=Path, default=PyreflyLock.DEFAULT_BASELINE)
        p.add_argument("--pyrefly-config", type=Path, default=None,
                       help="pyrefly.toml path (passed as -c when given)")
    args = parser.parse_args()

    return PyreflyLock(args.baseline, args.pyrefly_config).run(args.cmd)


if __name__ == "__main__":
    sys.exit(main())
