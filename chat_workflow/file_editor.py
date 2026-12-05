"""The editor tools a file step binds to its output path.

One tool per action, each with the arguments that action needs. The tools are
bound to the file, so the model cannot pass the wrong path, and a ``replace``
cannot omit the replacement text. A file step adds these after the file is
rejected so the model can inspect and repair it instead of regenerating it.
"""

# lucidlint: ignore-file class-module the editor and its bound tools change together

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal, NamedTuple

__all__ = ["EditorTools", "FileEditorTools", "StrReplaceEditor"]


class StrReplaceEditor:
    """A single text file the model can view and edit."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._history: list[str] = []

    def reset(self) -> None:
        """Start a new attempt: keep the file, forget this attempt's edits."""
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

    def _push(self) -> None:
        self._history.append(self._read())


class EditorTools(NamedTuple):
    """The bound editor tools, one named field per action."""

    view_file: Callable[..., str]
    create_file: Callable[..., str]
    replace_in_file: Callable[..., str]
    insert_in_file: Callable[..., str]
    undo_edit: Callable[..., str]


class FileEditorTools:
    """One tool per editor action, bound to one file.

    The tools take only what the action needs. The path is not a parameter: it
    is the file the step was given, so a wrong path is impossible. ``replace``
    requires both the old and the new text; to delete, pass an empty string.
    """

    def __init__(self, editor: StrReplaceEditor, path: Path) -> None:
        self._editor = editor
        self._path = Path(path)

    def view_file(self, view_range: list[int] | None = None) -> str:
        """Show the file with line numbers; optional view_range [start, end]."""
        return self._editor.run(
            command="view", path=str(self._path), view_range=view_range
        )

    def create_file(self, file_text: str) -> str:
        """Create or replace the file with file_text."""
        return self._editor.run(
            command="create", path=str(self._path), file_text=file_text
        )

    def replace_in_file(self, old_str: str, new_str: str) -> str:
        """Replace the unique old_str with new_str. To delete, pass new_str=''."""
        return self._editor.run(
            command="str_replace",
            path=str(self._path),
            old_str=old_str,
            new_str=new_str,
        )

    def insert_in_file(self, insert_line: int, new_str: str) -> str:
        """Insert new_str after insert_line (0 is the beginning)."""
        return self._editor.run(
            command="insert",
            path=str(self._path),
            insert_line=insert_line,
            new_str=new_str,
        )

    def undo_edit(self) -> str:
        """Revert the last edit."""
        return self._editor.run(command="undo_edit", path=str(self._path))

    def all(self) -> EditorTools:
        """The tools, in the order the prompt names them."""
        return EditorTools(
            view_file=self.view_file,
            create_file=self.create_file,
            replace_in_file=self.replace_in_file,
            insert_in_file=self.insert_in_file,
            undo_edit=self.undo_edit,
        )
