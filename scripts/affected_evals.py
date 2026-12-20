#!/usr/bin/env python3
"""Find the eval files affected by source changes, using the code-review-graph DB."""

from __future__ import annotations

import argparse
import ast
import os
import sqlite3
import subprocess
import sys
from collections import deque
from pathlib import Path

type DependencyMap = dict[str, set[str]]


class AffectedEvals:
    """The checkout layout and the eval dependency map built from the graph.

    Uses transitive dependency tracking via BFS on the graph's IMPORTS_FROM
    edges so that changing a deeply imported module (e.g. ``llm_interaction.py``)
    correctly triggers evals that depend on it through intermediate modules.

    Usage::

        python scripts/affected_evals.py                      # origin/main
        python scripts/affected_evals.py --git-base HEAD      # no changes
        python scripts/affected_evals.py --git-base HEAD~5    # last 5 commits
        python scripts/affected_evals.py --list               # full dep map
        python scripts/affected_evals.py --verbose            # readable output
    """

    # Files whose changes trigger ALL evals (they're imported by everything).
    UNIVERSAL_DEPS = {
        "tests/evals/helpers.py",
        "tests/conftest.py",
        "tests/__init__.py",
        "tests/evals/__init__.py",
    }

    def __init__(self) -> None:
        self.root: Path = Path(__file__).resolve().parent.parent
        self.graph_db: Path = self.root / ".code-review-graph" / "graph.db"
        self.eval_dir: Path = self.root / "tests" / "evals"
        self.changed: list[str] = []
        self.dep_map: DependencyMap = {}

    def changed_files(self, git_base: str) -> list[str]:
        """Record and return the changed paths since *git_base*."""
        result = subprocess.run(
            ["git", "diff", "--name-only", git_base],
            capture_output=True, text=True, cwd=self.root,
        )
        if result.returncode != 0:
            print(f"Error: git diff failed: {result.stderr.strip()}", file=sys.stderr)
            sys.exit(1)
        self.changed = [f for f in result.stdout.strip().split("\n") if f]
        return self.changed

    def all_eval_files(self) -> list[Path]:
        """Return all ``test_*.py`` files in the evals directory tree."""
        return sorted(self.eval_dir.rglob("test_*.py"))

    @staticmethod
    def _file_for_qualified(cursor: sqlite3.Cursor, qualified: str) -> str | None:
        """Return the file path for a qualified node name, or None."""
        cursor.execute(
            "SELECT file_path FROM nodes WHERE qualified_name = ? LIMIT 1",
            (qualified,),
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def transitive_dep_map(self) -> DependencyMap:
        """Build ``{eval_relpath: set(source_relpaths)}`` and keep it on self.

        For each eval file, follows ``IMPORTS_FROM`` edges transitively so
        that a change to ``llm_interaction.py`` triggers evals that import
        ``workflow_step.py`` (which imports ``llm_interaction.py``).
        """
        self.dep_map = (
            self._from_graph() if self.graph_db.exists() else self._fallback_ast_deps()
        )
        return self.dep_map

    def _from_graph(self) -> DependencyMap:
        """Walk the graph's IMPORTS_FROM edges from every eval file's nodes."""
        conn = sqlite3.connect(str(self.graph_db))
        cursor = conn.cursor()

        # Find all eval test files known to the graph
        cursor.execute(
            "SELECT DISTINCT file_path FROM nodes "
            "WHERE file_path LIKE '%tests/evals/%test_%' AND kind = 'Test'"
        )
        eval_paths = {row[0] for row in cursor.fetchall()}

        dep_map: DependencyMap = {}

        for eval_path in sorted(eval_paths):
            rel = os.path.relpath(eval_path, str(self.root))

            # BFS from every node in this eval file
            cursor.execute(
                "SELECT qualified_name FROM nodes WHERE file_path = ?",
                (eval_path,),
            )
            queue: deque[str] = deque()
            for (qn,) in cursor.fetchall():
                if qn:
                    queue.append(qn)

            visited: set[str] = set()
            sources: set[str] = set()

            while queue:
                current = queue.popleft()
                if current in visited:
                    continue
                visited.add(current)

                # Follow IMPORTS_FROM edges outward
                cursor.execute(
                    "SELECT DISTINCT e.target_qualified FROM edges e "
                    "WHERE e.source_qualified = ? AND e.kind = 'IMPORTS_FROM'",
                    (current,),
                )
                for (target,) in cursor.fetchall():
                    if target not in visited:
                        queue.append(target)
                    target_file = self._file_for_qualified(cursor, target)
                    if target_file:
                        target_rel = os.path.relpath(target_file, str(self.root))
                        sources.add(target_rel)

            if sources:
                dep_map[rel] = sources

        conn.close()
        return dep_map

    def _fallback_ast_deps(self) -> DependencyMap:
        """Fallback: parse import statements from eval files (no graph DB)."""
        dep_map: DependencyMap = {}
        for ef in self.all_eval_files():
            rel = os.path.relpath(str(ef), str(self.root))
            try:
                tree = ast.parse(ef.read_text())
                sources: set[str] = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            sources.add(alias.name.replace(".", "/"))
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        sources.add(node.module.replace(".", "/"))
                if sources:
                    dep_map[rel] = sources
            except SyntaxError as exc:
                print(f"skipping unparsable {ef}: {exc}", file=sys.stderr)
                continue
        return dep_map

    def find_affected(self) -> list[str]:
        """Return sorted eval paths affected by the recorded changed files.

        An eval is affected if any of its transitive source dependencies
        matches a changed file, or if the eval file itself was changed.
        Universal deps (helpers.py, conftest.py) always trigger all evals.
        """
        changed_files = self.changed
        if not changed_files:
            return []

        # Collect all eval paths once
        all_evals = sorted(self.dep_map.keys())

        # Check universal deps first
        for cf in changed_files:
            if cf in self.UNIVERSAL_DEPS or cf.startswith("tests/evals/"):
                return all_evals

        affected: set[str] = set()

        # If an eval file itself changed, always include it
        for cf in changed_files:
            for ev in all_evals:
                if cf == ev:
                    affected.add(ev)

        # Check transitive dependency matches
        for cf in changed_files:
            for eval_path, sources in self.dep_map.items():
                if eval_path in affected:
                    continue  # already included
                for src in sources:
                    if cf == src or cf.startswith(src.rstrip(".py").rsplit("/", 1)[0] + "/"):
                        affected.add(eval_path)
                        break

        return sorted(affected)

    def show_dependency_map(self) -> None:
        """Pretty-print the transitive dependency map."""
        for eval_path in sorted(self.dep_map):
            sources = self.dep_map[eval_path]
            print(f"{eval_path}")
            for src in sorted(sources):
                print(f"  <- {src}")
            print()

    @staticmethod
    def _print_items(label: str, items: list[str]) -> None:
        """Print a labelled list with its item count, then a blank line."""
        print(f"{label} ({len(items)}):")
        for item in items:
            print(f"  {item}")
        print()


def main():
    """Find the evals affected by changes since a git ref and print them."""
    parser = argparse.ArgumentParser(
        description="Find eval files affected by source changes (via code-review-graph)"
    )
    parser.add_argument(
        "--git-base", default="origin/main",
        help="Git ref to diff against (default: origin/main)",
    )
    parser.add_argument("--verbose", action="store_true", help="Human-readable output")
    parser.add_argument("--list", action="store_true", help="Show full dependency map")
    args = parser.parse_args()

    finder = AffectedEvals()
    finder.transitive_dep_map()

    if args.list:
        finder.show_dependency_map()
        return

    changed_files = finder.changed_files(args.git_base)

    if args.verbose:
        finder._print_items("Changed files", changed_files)

    affected = finder.find_affected()

    if not args.verbose:
        if affected:
            print(" ".join(affected))
        return

    if affected:
        finder._print_items("Affected evals", affected)
    else:
        print("No evals affected by current changes.")


if __name__ == "__main__":
    main()
