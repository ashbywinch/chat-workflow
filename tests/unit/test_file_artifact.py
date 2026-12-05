"""A file artifact is the file itself, not a field in a JSON result."""

# lucidlint: ignore-file fakefs the file artifact is the code under test; it writes a real file

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar, override
from unittest.mock import patch

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryImage

from chat_workflow import (
    BinaryFileArtifact,
    TextFileArtifact,
    ValidationError,
)
from chat_workflow.file_artifact import FileOutput, FileResult
from chat_workflow.mixins import RulePassed, RuleVerdicts


class _Note(TextFileArtifact):
    extension = ".txt"
    media_type = "text/plain"


class _BadNote(TextFileArtifact):
    extension = ".txt"
    media_type = "text/plain"

    @classmethod
    @override
    def validate_content(cls, content: str | bytes) -> str | None:
        if not str(content).lstrip().startswith("# "):
            return "The note must start with a heading (# ...)."
        return None


class _Image(BinaryFileArtifact):
    extension = ".png"
    media_type = "image/png"


class _JudgedNote(TextFileArtifact):
    """A file artifact with a judged rule: the file uses the same judge."""

    extension = ".txt"
    media_type = "text/plain"
    _validation_rules: ClassVar[list[str]] = ["The note contains a greeting"]
    judged: ClassVar[list[tuple[str, list[str]]]] = []

    @classmethod
    @override
    def _judge_rules(cls, data: str, rules: list[str]) -> RuleVerdicts:
        cls.judged.append((data, rules))
        return RuleVerdicts(
            verdicts=[
                RulePassed(
                    rule=rules[0],
                    reasoning="The content has the greeting.",
                    verdict="pass",
                    evidence="hello",
                )
            ]
        )


class _BadImage(BinaryFileArtifact):
    extension = ".png"
    media_type = "image/png"

    @classmethod
    @override
    def validate_content(cls, content: str | bytes) -> str | None:
        data = content if isinstance(content, bytes) else content.encode()
        if not data.startswith(b"\x89PNG"):
            return "The image must be a PNG."
        return None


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
            _BadNote.write("A note without a heading.", path=Path(tmp) / "note.txt")

    def test_the_judge_payload_includes_the_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _Note.write("hello", path=Path(tmp) / "note.txt")

            payload = json.loads(artifact._judge_payload())

            self.assertEqual(payload["content"], "hello\n")
            self.assertEqual(payload["media_type"], "text/plain")

    def test_a_file_uses_the_same_rule_judge_as_an_object(self):
        """The judge transport and payload are the object path's, not a copy."""
        _JudgedNote.judged = []
        with (
            patch.dict(os.environ, {"CHAT_WORKFLOW_SKIP_LLM_VALIDATION": "0"}),
            tempfile.TemporaryDirectory() as tmp,
        ):
            _JudgedNote.write("hello", path=Path(tmp) / "note.txt")

        self.assertEqual(len(_JudgedNote.judged), 1)
        data, rules = _JudgedNote.judged[0]
        self.assertEqual(json.loads(data)["content"], "hello\n")
        self.assertEqual(rules, ["The note contains a greeting"])

    def test_the_filename_and_default_path_come_from_the_artifact(self):
        self.assertEqual(_Note.filename({}), "_note.txt")
        self.assertEqual(
            _Note.default_path({}, Path("/tmp")),
            Path("/tmp/_note.txt"),
        )


class TestFileResult(unittest.TestCase):
    """The validator writes and checks the file before the reply is accepted."""

    def test_an_image_is_written_and_validated_inside_the_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            result = FileResult(FileOutput(artifact_type=_Image, path=path))
            image = BinaryImage(data=b"\x89PNG", media_type="image/png")

            returned = result.validate(image)

            self.assertIs(returned, image)
            self.assertEqual(path.read_bytes(), b"\x89PNG")
            assert isinstance(result.artifact, _Image)
            self.assertEqual(result.artifact.data, b"\x89PNG")

    def test_a_rejected_image_is_a_retry_and_costs_a_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = FileResult(
                FileOutput(artifact_type=_BadImage, path=Path(tmp) / "i.png")
            )

            with self.assertRaises(ModelRetry):
                result.validate(
                    BinaryImage(data=b"not a png", media_type="image/png")
                )

            self.assertIsNone(result.artifact)


class TestBinaryFileArtifact(unittest.TestCase):
    def test_writing_returns_the_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _Image.write(b"\x89PNG", path=Path(tmp) / "image.png")

            self.assertEqual(artifact.data, b"\x89PNG")
            self.assertEqual(artifact.media_type, "image/png")
            self.assertEqual(artifact.size, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
