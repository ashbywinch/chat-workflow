"""PyreflyLock: both-direction drift detection on top of pyrefly's baseline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .diagnostic import Diagnostic
from .diagnostickey import DiagnosticKey


class PyreflyLock:
    """The committed baseline and the diagnostics the current code produces.

    Pyrefly's built-in baseline is a one-way filter: it suppresses errors that
    match the baseline but never checks whether a baseline entry is STALE (an
    error the code no longer produces). basedpyright's lock mode fails on drift
    in BOTH directions, and that property caught a real CI regression (a fix
    removed a diagnostic without refreshing the baseline). This class restores
    the both-direction contract on pyrefly's fast engine.

    The error key is (path, line, column, name) — the same schema as pyrefly's
    own baseline file, so update-baseline output is directly reusable.
    """

    DEFAULT_BASELINE = Path(".pyrefly-baseline.json")

    def __init__(self, baseline: Path, pyrefly_config: Path | None = None) -> None:
        self.baseline: Path = baseline
        self.extra_args: list[str] = (
            ["-c", str(pyrefly_config)] if pyrefly_config else []
        )
        self.errors: list[Diagnostic] = []
        self.expected: list[Diagnostic] = []

    @staticmethod
    def _binary() -> str:
        """Prefer the project venv's pyrefly, else PATH (uv tool installs)."""
        venv = Path(".venv/bin/pyrefly")
        if venv.is_file():
            return str(venv)
        return "pyrefly"

    @staticmethod
    def error_key(e: Diagnostic) -> DiagnosticKey:
        """(path, line, column, name) — None-safe, so unlocated diagnostics
        compare and sort stably instead of crashing or collapsing."""
        return DiagnosticKey(
            e.get("path") or "", e.get("line") or 0, e.get("column") or 0,
            e.get("name") or "",
        )

    def current_errors(self) -> list[Diagnostic]:
        """Run pyrefly (no baseline) and record the full error list."""
        proc = subprocess.run(
            [self._binary(), "check", "--output-format", "json", *self.extra_args],
            capture_output=True,
            text=True,
        )
        if proc.returncode not in (0, 1):
            # pyrefly exits 1 when errors exist (expected); anything else is a
            # real failure (config, crash) — surface it.
            sys.stderr.write(proc.stderr or proc.stdout)
            sys.exit(proc.returncode)
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            sys.stderr.write(f"pyrefly returned non-JSON output:\n{proc.stdout}\n{proc.stderr}\n")
            sys.exit(2)
        self.errors = data.get("errors", [])
        return self.errors

    def load_baseline(self) -> list[Diagnostic]:
        """Read the committed baseline and record it as the expected set."""
        if self.baseline.is_file():
            self.expected = json.loads(self.baseline.read_text()).get("errors", [])
        else:
            self.expected = []
        return self.expected

    def update_baseline(self) -> int:
        """Write the current errors to the baseline, sorted by the diff key."""
        # Sort by the same key the diff uses — (path, line, column, name) with
        # identical defaults — so the committed file is canonical with respect
        # to the comparison.
        ordered = sorted(self.errors, key=self.error_key)
        self.baseline.write_text(json.dumps({"errors": ordered}, indent=1) + "\n")
        print(f"pyrefly-lock: wrote baseline with {len(ordered)} errors to {self.baseline}")
        return 0

    def check(self) -> int:
        """Exit 0 only when the current and expected error sets are identical."""
        current = {self.error_key(e): e for e in self.errors}
        baseline = {self.error_key(e): e for e in self.expected}
        new_keys = current.keys() - baseline.keys()
        stale_keys = baseline.keys() - current.keys()

        if new_keys:
            print(f"pyrefly-lock: {len(new_keys)} NEW error(s) not in the baseline:")
            for k in sorted(new_keys):
                e = current[k]
                print(f"  {e.get('path')}:{e.get('line')}:{e.get('column')} "
                      f"[{e.get('name')}] {e.get('concise_description', '')}")
            print("  Fix: fix the code, or run: scripts/pyrefly-lock.py update-baseline")

        if stale_keys:
            plural = "y" if len(stale_keys) == 1 else "ies"
            print(f"pyrefly-lock: {len(stale_keys)} STALE baseline entr{plural} "
                  f"(error no longer produced — the code changed without refreshing the baseline):")
            for k in sorted(stale_keys):
                e = baseline[k]
                print(f"  {e.get('path')}:{e.get('line')}:{e.get('column')} [{e.get('name')}]")
            print("  Fix: run: scripts/pyrefly-lock.py update-baseline && commit the refresh")

        if new_keys or stale_keys:
            return 1

        n = len(baseline)
        print(f"pyrefly-lock: clean — {n} baselined error{'s' if n != 1 else ''} match the current code.")
        return 0

    def run(self, command: str) -> int:
        """Load the current and expected diagnostics, then check or refresh."""
        self.current_errors()
        self.load_baseline()
        if command == "update-baseline":
            return self.update_baseline()
        return self.check()
