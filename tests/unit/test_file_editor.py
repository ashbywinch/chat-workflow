"""The file editor tools: view, create, replace, insert, undo.

One tool per action, bound to the file. The tools take only the arguments the
action needs; the path is bound, and a replacement cannot omit its new text.
"""

# lucidlint: ignore-file fakefs the editor is the code under test; it writes a real file

import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

from chat_workflow import FileOutput, TextFileArtifact
from chat_workflow.file_editor import StrReplaceEditor


class _Note(TextFileArtifact):
    extension = ".txt"
    media_type = "text/plain"


class TestFileEditorTools(unittest.TestCase):
    def _tools(self, path: Path) -> dict[str, Callable[..., str]]:
        output = FileOutput(artifact_type=_Note, path=path)
        return {tool.__name__: tool for tool in output.editor_tools()}

    def test_view_numbers_lines_and_honours_a_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("one\ntwo\nthree\n")
            tools = self._tools(path)

            full = tools["view_file"]()
            part = tools["view_file"](view_range=[2, 3])

            self.assertIn("1: one", full)
            self.assertIn("3: three", full)
            self.assertIn("2: two", part)
            self.assertNotIn("1: one", part)

    def test_replace_requires_a_unique_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("bad\n")
            tools = self._tools(path)

            missing = tools["replace_in_file"](old_str="absent", new_str="good")
            edited = tools["replace_in_file"](old_str="bad", new_str="good")

            self.assertIn("not found", missing)
            self.assertIn("Edited", edited)
            self.assertEqual(path.read_text(), "good\n")

    def test_replace_rejects_an_ambiguous_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("x\nx\n")
            tools = self._tools(path)

            result = tools["replace_in_file"](old_str="x", new_str="y")

            self.assertIn("2 times", result)
            self.assertEqual(path.read_text(), "x\nx\n")

    def test_insert_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("one\nthree\n")
            tools = self._tools(path)

            inserted = tools["insert_in_file"](insert_line=1, new_str="two")
            after = path.read_text()
            undone = tools["undo_edit"]()

            self.assertIn("Inserted", inserted)
            self.assertEqual(after, "one\ntwo\nthree\n")
            self.assertIn("Reverted", undone)
            self.assertEqual(path.read_text(), "one\nthree\n")

    def test_create_then_load_through_the_file_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            tools = self._tools(path)

            result = tools["create_file"](file_text="a note\n")
            artifact = _Note.load(path=path)

            self.assertIn("Created", result)
            self.assertEqual(artifact.text, "a note\n")

    def test_the_tools_are_bound_to_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            tools = self._tools(path)

            self.assertEqual(
                set(tools),
                {
                    "view_file",
                    "create_file",
                    "replace_in_file",
                    "insert_in_file",
                    "undo_edit",
                },
            )
            # The path is bound; a tool does not accept one.
            for tool in tools.values():
                self.assertNotIn("path", tool.__annotations__)

    def test_the_underlying_editor_still_rejects_a_wrong_direct_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("one\n")
            editor = StrReplaceEditor(path)

            result = editor.run(command="view", path=str(Path(tmp) / "other.txt"))

            self.assertIn("path must be", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
