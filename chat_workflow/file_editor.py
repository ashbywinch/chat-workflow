"""A text-file editor with the command shape agents already know.

``str_replace_editor`` is the common view/create/str_replace/insert/undo_edit
tool. A file step binds it to its output path; after the framework rejects a
file, the model can inspect and edit the file instead of regenerating it.
"""

# lucidlint: ignore-file class-module StrReplaceEditor is this module's one tool; the file name states its role

from __future__ import annotations

from pathlib import Path
from typing import Literal

__all__ = ["StrReplaceEditor"]


class StrReplaceEditor:
    """A single text file the model can view and edit."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.edited = False
        self._history: list[str] = []

    def reset(self) -> None:
        """Start a new attempt: keep the file, forget this attempt's edits."""
        self.edited = False
        self._history.clear()

    # lucidlint: ignore long-param-list the common str_replace_editor command shape
    def run(
        self,
        *,
        command: Literal["view", "create", "str_replace", "insert", "undo_edit"],
        path: str,
        file_text: str | None = None,
        insert_line: int | None = None,
        new_str: str | None = None,
        old_str: str | None = None,
        view_range: list[int] | None = None,
    ) -> str:
        """Run one editor command and return the tool result."""
        if Path(path).expanduser().resolve() != self.path.resolve():
            return f"The path must be {self.path}."
        if command == "view":
            return self._view(view_range)
        if command == "create":
            if file_text is None:
                return "create needs file_text."
            self._push()
            self._write(file_text)
            return f"Created {self.path}."
        if command == "str_replace":
            if old_str is None or new_str is None:
                return "str_replace needs old_str and new_str."
            if not old_str:
                return "old_str must not be empty."
            text = self._read()
            count = text.count(old_str)
            if count == 0:
                return "old_str was not found in the file."
            if count > 1:
                return f"old_str appears {count} times; it must be unique."
            self._push()
            self._write(text.replace(old_str, new_str, 1))
            return f"Edited {self.path}."
        if command == "insert":
            if insert_line is None or new_str is None:
                return "insert needs insert_line and new_str."
            lines = self._read().splitlines()
            if not 0 <= insert_line <= len(lines):
                return f"insert_line must be between 0 and {len(lines)}."
            self._push()
            lines[insert_line:insert_line] = new_str.splitlines()
            self._write("\n".join(lines) + "\n")
            return f"Inserted at line {insert_line} of {self.path}."
        if command == "undo_edit":
            if not self._history:
                return "There is no edit to undo."
            self._write(self._history.pop())
            return f"Reverted the last edit to {self.path}."
        return f"Unknown command: {command}."

    def _view(self, view_range: list[int] | None) -> str:
        text = self._read()
        lines = text.splitlines()
        if not lines:
            return f"{self.path} is empty."
        start = 1
        end = len(lines)
        if view_range:
            if len(view_range) != 2:
                return "view_range must be [start, end]."
            start, end = view_range
            if end == -1:
                end = len(lines)
            if not (1 <= start <= end <= len(lines)):
                return f"view_range must be within 1-{len(lines)}."
        body = "\n".join(
            f"{number}: {lines[number - 1]}" for number in range(start, end + 1)
        )
        return f"{self.path} (lines {start}-{end} of {len(lines)}):\n{body}"

    def _read(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def _write(self, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(text, encoding="utf-8")
        self.edited = True

    def _push(self) -> None:
        self._history.append(self._read())
