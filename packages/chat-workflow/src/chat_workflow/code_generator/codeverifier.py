"""Format generated source, hold it to ``ruff check``, and load its module."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

__all__ = ["CodeVerifier"]


class CodeVerifier:
    """Check one generated module, then import or reload it.

    Formatting is deterministic and semantics-preserving. A lint violation is
    raised, never auto-fixed: the caller (or the model that produced the code)
    is the one that has to correct it.
    """

    def __init__(self, code: str = "") -> None:
        self.code: str = code

    def verify(self) -> str:
        """Format ``code``, then raise if ``ruff check`` finds a violation."""
        formatted = self._format(self.code)
        violations = self._violations(formatted)
        if violations:
            raise RuntimeError("Generated code failed `ruff check`:\n" + "\n".join(violations))
        return formatted

    @staticmethod
    def import_module(path: str):
        """Import a module by dotted path, or return ``None`` if it cannot be."""
        try:
            return importlib.import_module(path)
        except ImportError:
            return None

    @staticmethod
    def reload_module(path: str):
        """Reload an already-imported module by dotted path."""
        return importlib.reload(importlib.import_module(path))

    @staticmethod
    def _violations(code: str) -> list[str]:
        """Run ``ruff check`` on a generated module and return its diagnostics."""
        ruff = CodeVerifier._find_ruff()
        repo_root = Path.cwd()
        proc = subprocess.run(
            [
                ruff,
                "check",
                "--output-format=concise",
                "--stdin-filename",
                "generated_component.py",
                "-",
            ],
            input=code,
            text=True,
            capture_output=True,
            cwd=repo_root,
            timeout=10,
        )
        if proc.returncode == 0:
            return []
        return [line for line in proc.stdout.splitlines() if line.strip()]

    @staticmethod
    def _format(code: str) -> str:
        """Format a generated module the way the repository formats its own code."""
        ruff = CodeVerifier._find_ruff()
        repo_root = Path.cwd()
        proc = subprocess.run(
            [
                ruff,
                "format",
                "--stdin-filename",
                "generated_component.py",
                "-",
            ],
            input=code,
            text=True,
            capture_output=True,
            cwd=repo_root,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return code
        return proc.stdout

    @staticmethod
    def _find_ruff() -> str:
        """Locate the ``ruff`` executable, searching the venv bin dir first."""
        # Check alongside the current Python interpreter first (venv bin dir)
        venv_bin = os.path.dirname(sys.executable)
        candidate = os.path.join(venv_bin, "ruff")
        if os.path.isfile(candidate):
            return candidate

        # Fall back to PATH lookup
        found = shutil.which("ruff")
        if found is not None:
            return found

        raise RuntimeError("ruff executable not found. Install it with: pip install ruff")
