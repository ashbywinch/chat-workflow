"""The str_replace_editor tool: view, edit, insert, undo."""

# lucidlint: ignore-file fakefs the editor is the code under test; it writes a real file

import tempfile
import unittest
from pathlib import Path

from chat_workflow import FileOutput, TextFileArtifact


class _Note(TextFileArtifact):
    extension = ".txt"
    media_type = "text/plain"


class TestStrReplaceEditor(unittest.TestCase):
    def _tool(self, path: Path):
        return FileOutput(artifact_type=_Note, path=path).editor_tool()

    def test_view_numbers_lines_and_honours_a_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("one\ntwo\nthree\n")
            tool = self._tool(path)

            full = tool(command="view", path=str(path))
            part = tool(command="view", path=str(path), view_range=[2, 3])

            self.assertIn("1: one", full)
            self.assertIn("3: three", full)
            self.assertIn("2: two", part)
            self.assertNotIn("1: one", part)

    def test_str_replace_requires_a_unique_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("bad\n")
            tool = self._tool(path)

            missing = tool(
                command="str_replace",
                path=str(path),
                old_str="absent",
                new_str="good",
            )
            edited = tool(
                command="str_replace",
                path=str(path),
                old_str="bad",
                new_str="good",
            )

            self.assertIn("not found", missing)
            self.assertIn("Edited", edited)
            self.assertEqual(path.read_text(), "good\n")

    def test_str_replace_rejects_an_ambiguous_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("x\nx\n")
            tool = self._tool(path)

            result = tool(
                command="str_replace", path=str(path), old_str="x", new_str="y"
            )

            self.assertIn("2 times", result)
            self.assertEqual(path.read_text(), "x\nx\n")

    def test_insert_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("one\nthree\n")
            tool = self._tool(path)

            inserted = tool(
                command="insert",
                path=str(path),
                insert_line=1,
                new_str="two",
            )
            after = path.read_text()
            undone = tool(command="undo_edit", path=str(path))

            self.assertIn("Inserted", inserted)
            self.assertEqual(after, "one\ntwo\nthree\n")
            self.assertIn("Reverted", undone)
            self.assertEqual(path.read_text(), "one\nthree\n")

    def test_create_then_load_through_the_file_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            output = FileOutput(artifact_type=_Note, path=path)
            tool = output.editor_tool()

            result = tool(
                command="create", path=str(path), file_text="a note\n"
            )
            artifact = _Note.load(path=path)

            self.assertIn("Created", result)
            self.assertTrue(output.edited)
            self.assertEqual(artifact.text, "a note\n")

    def test_a_wrong_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("one\n")
            tool = self._tool(path)

            result = tool(command="view", path=str(Path(tmp) / "other.txt"))

            self.assertIn("path must be", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
