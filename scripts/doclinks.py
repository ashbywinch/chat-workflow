#!/usr/bin/env python3
"""Check that every relative markdown link in the docs set resolves.

The docs set is `README.md`, `AGENTS.md`, and every `docs/**/*.md`. Absolute
URLs, in-page anchors, and links containing `=` or spaces are skipped. A link
that escapes the repo (e.g. into `.sisyphus/`) is a failure: the target would
not exist for anyone reading the committed tree.

The repo root is derived from this file's location (`scripts/` sits at the
root), so the check keeps working when test modules move. Run via
`make docs-check`; `tests/unit/test_docs_links.py` calls `DocLinks.find_broken_links()`
so `make test` covers it too.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar


class DocLinks:
    """Check every relative markdown link in the docs set."""

    LINK_RE: ClassVar[re.Pattern[str]] = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")

    def __init__(self, root: Path | None = None) -> None:
        self.root: Path = root or Path(__file__).resolve().parent.parent

    def doc_files(self) -> list[Path]:
        """Every document in the docs set."""
        return [
            self.root / "README.md",
            self.root / "AGENTS.md",
            *sorted((self.root / "docs").rglob("*.md")),
        ]

    @staticmethod
    def _is_skipped(url: str) -> bool:
        """True for absolute URLs, anchors, and links with queries or spaces."""
        return (
            url.startswith("http://")
            or url.startswith("https://")
            or url.startswith("#")
            or "=" in url
            or " " in url
        )

    def _relative_links(self, md_file: Path) -> Iterator[tuple[str, Path]]:
        text = md_file.read_text(encoding="utf-8")
        for match in self.LINK_RE.finditer(text):
            url = match.group(2).strip()
            if self._is_skipped(url):
                continue
            if "#" in url:
                url = url[: url.index("#")]
            yield match.group(1), (md_file.parent / url).resolve()

    def find_broken_links(self) -> list[str]:
        """Return one message per broken link; empty means every link resolves."""
        failures: list[str] = []
        for md_file in self.doc_files():
            for link_text, target in self._relative_links(md_file):
                rel_source = md_file.relative_to(self.root)
                if not target.is_relative_to(self.root):
                    failures.append(f"{rel_source}: link '{link_text}' -> {target} (outside repo)")
                elif not target.exists():
                    failures.append(f"{rel_source}: link '{link_text}' -> {target.relative_to(self.root)}")
        return failures

    def main(self) -> int:
        """Print the result and return the process exit code."""
        failures = self.find_broken_links()
        if failures:
            print("Broken relative links:")
            for failure in failures:
                print(f"  {failure}")
            return 1
        print(f"docs-check: {len(self.doc_files())} files, every relative link resolves.")
        return 0


if __name__ == "__main__":
    sys.exit(DocLinks().main())
