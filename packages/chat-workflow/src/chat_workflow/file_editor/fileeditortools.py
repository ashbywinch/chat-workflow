"""FileEditorTools: one editor tool per action, bound to one file."""

from __future__ import annotations

from pathlib import Path

from .editortools import EditorTools
from .strreplaceeditor import StrReplaceEditor


class FileEditorTools:
    """One tool per editor action, bound to one file.

    The tools take only what the action needs. The path is not a parameter: it
    is the file the step was given, so a wrong path is impossible. ``replace``
    requires both the old and the new text; to delete, pass an empty string.
    """

    def __init__(self, editor: StrReplaceEditor, path: Path) -> None:
        self._editor: StrReplaceEditor = editor
        self._path: Path = Path(path)

    def view_file(self, view_range: list[int] | None = None) -> str:
        """Show the file with line numbers; optional view_range [start, end]."""
        return self._editor.run(command="view", path=str(self._path), view_range=view_range)

    def create_file(self, file_text: str) -> str:
        """Create or replace the file with file_text."""
        return self._editor.run(command="create", path=str(self._path), file_text=file_text)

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
