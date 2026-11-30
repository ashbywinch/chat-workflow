"""A file artifact is the file itself, not a field in a JSON result."""

# lucidlint: ignore-file fakefs the file artifact is the code under test; it writes a real file

import json
import tempfile
import unittest
from pathlib import Path
from typing import override

from chat_workflow import (
    BinaryFileArtifact,
    TextFileArtifact,
    ValidationError,
)


class _Note(TextFileArtifact):
    extension = ".txt"
    media_type = "text/plain"


class _BadNote(TextFileArtifact):
    extension = ".txt"
    media_type = "text/plain"

    @classmethod
    @override
    def validate_content(cls, content: str | bytes) -> str | None:
        if "bad" in str(content):
            return "The note must not contain 'bad'."
        return None


class _Image(BinaryFileArtifact):
    extension = ".png"
    media_type = "image/png"


class TestTextFileArtifact(unittest.TestCase):
    def test_writing_returns_the_file_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"

            artifact = _Note.write("hello", path=path)

            self.assertEqual(artifact.path, path)
            self.assertEqual(artifact.text, "hello\n")
            self.assertEqual(artifact.media_type, "text/plain")
            self.assertEqual(artifact.size, 6)
            self.assertTrue(artifact.sha256)

    def test_one_markdown_fence_is_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _Note.write("```\nhello\n```", path=Path(tmp) / "note.txt")

            self.assertEqual(artifact.text, "hello\n")

    def test_a_content_rule_rejects_before_the_caller_sees_it(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValidationError):
            _BadNote.write("this is bad", path=Path(tmp) / "note.txt")

    def test_the_judge_payload_includes_the_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _Note.write("hello", path=Path(tmp) / "note.txt")

            payload = json.loads(artifact._judge_payload())

            self.assertEqual(payload["content"], "hello\n")
            self.assertEqual(payload["media_type"], "text/plain")

    def test_the_filename_and_default_path_come_from_the_artifact(self):
        self.assertEqual(_Note.filename({}), "_note.txt")
        self.assertEqual(
            _Note.default_path({}, Path("/tmp")),
            Path("/tmp/_note.txt"),
        )


class TestBinaryFileArtifact(unittest.TestCase):
    def test_writing_returns_the_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _Image.write(b"\x89PNG", path=Path(tmp) / "image.png")

            self.assertEqual(artifact.data, b"\x89PNG")
            self.assertEqual(artifact.media_type, "image/png")
            self.assertEqual(artifact.size, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
