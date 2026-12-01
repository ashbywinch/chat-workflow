"""A file step returns the file, not a JSON field.

The model writes plain text; the framework writes the file, validates it, and
returns a Pydantic file artifact.
"""

# lucidlint: ignore-file fakefs the file step is the code under test; it writes a real file

import tempfile
import unittest
from pathlib import Path
from typing import override

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from chat_workflow import (
    Session,
    SessionLog,
    TextFileArtifact,
    atomic_workflow,
)
from chat_workflow.exceptions import TurnLimitExceededError
from chat_workflow.session import UserIO
from chat_workflow.transcript import render
from chat_workflow.turn_budget import TurnBudget
from tests.conftest import FakeConfig, ScriptedModel


class _IO(UserIO):
    @override
    def display(self, message: str) -> None:
        pass

    @override
    def prompt(self, label: str) -> str:
        return ""


class _Report(TextFileArtifact):
    extension = ".md"
    media_type = "text/markdown"

    @classmethod
    @override
    def validate_content(cls, content: str | bytes) -> str | None:
        if not str(content).lstrip().startswith("# "):
            return "The report must start with a heading (# ...)."
        return None


class _StructuredReport(TextFileArtifact):
    extension = ".md"
    media_type = "text/markdown"
    transport = "structured"

    @classmethod
    @override
    def validate_content(cls, content: str | bytes) -> str | None:
        if not str(content).lstrip().startswith("# "):
            return "The report must start with a heading (# ...)."
        return None


@atomic_workflow(chat=False)
def write_report(
    topic: str,
    *,
    session: Session,
    output_path: Path,
) -> _Report:
    """Write one short report about {topic}. Return only the file content."""
    ...  # type: ignore[reportReturnType]  # the step decorator supplies the body


@atomic_workflow(chat=False)
def write_structured_report(
    topic: str,
    *,
    session: Session,
    output_path: Path,
) -> _StructuredReport:
    """Write one short report about {topic}. Return the content."""
    ...  # type: ignore[reportReturnType]  # the step decorator supplies the body


def _session(texts: list[object]) -> Session:
    config = FakeConfig()
    responses = [
        ModelResponse(parts=[TextPart(text)]) if isinstance(text, str) else text
        for text in texts
    ]
    config.model_client = FunctionModel(ScriptedModel(responses))
    return Session(io=_IO(), state=SessionLog(), config=config)


class TestFileStep(unittest.TestCase):
    def test_the_model_writes_the_file_and_the_step_returns_the_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(["# A short report."])

            result = write_report(
                topic="the weather",
                session=session,
                output_path=path,
            )

            self.assertIsInstance(result, _Report)
            self.assertEqual(result.path, path)
            self.assertEqual(result.text, "# A short report.\n")
            self.assertEqual(path.read_text(), "# A short report.\n")

    def test_a_content_failure_is_retried_with_the_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(["A report without a heading.", "# A good report."])

            result = write_report(
                topic="the weather",
                session=session,
                output_path=path,
            )

            self.assertEqual(result.text, "# A good report.\n")
            self.assertEqual(path.read_text(), "# A good report.\n")

    def test_the_structured_transport_returns_the_file_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(
                [
                    {
                        "intent": "success",
                        "result": {"content": "# A short report.\n"},
                    }
                ]
            )

            result = write_structured_report(
                topic="the weather", session=session, output_path=path
            )

            self.assertIsInstance(result, _StructuredReport)
            self.assertEqual(result.text, "# A short report.\n")

    def test_the_structured_transport_retries_on_a_content_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(
                [
                    {"intent": "success", "result": {"content": "No heading.\n"}},
                    {"intent": "success", "result": {"content": "# Good.\n"}},
                ]
            )

            result = write_structured_report(
                topic="the weather", session=session, output_path=path
            )

            self.assertEqual(result.text, "# Good.\n")

    def test_an_empty_answer_does_not_truncate_the_file(self):
        """Empty content means the file stands; it never erases an edit."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(
                [
                    {"intent": "success", "result": {"content": "Draft without a heading\n"}},
                    {"intent": "success", "result": {"content": ""}},
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="str_replace_editor",
                                args={
                                    "command": "str_replace",
                                    "path": str(path),
                                    "old_str": "Draft without a heading",
                                    "new_str": "# Good report",
                                },
                            )
                        ]
                    ),
                    {"intent": "success", "result": {"content": ""}},
                ]
            )

            result = write_structured_report(
                topic="the weather", session=session, output_path=path
            )

            self.assertEqual(result.text, "# Good report\n")
            self.assertEqual(path.read_text(), "# Good report\n")

    def test_a_failed_run_keeps_its_turns_in_the_record(self):
        """The reasoning and the rejection survive a run that gives up."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(
                [{"intent": "success", "result": {"content": "No heading.\n"}}]
            )
            session.budget = TurnBudget(2)

            with self.assertRaises(TurnLimitExceededError):
                write_structured_report(
                    topic="the weather", session=session, output_path=path
                )

            record = render(session.state.messages, audience="all")
            self.assertIn("The report must start with a heading", record)

    def test_the_output_path_is_not_a_prompt_parameter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            session = _session(["# A short report."])

            write_report(topic="the weather", session=session, output_path=path)

            prompt = session.state.messages[0]
            # The system prompt is the first request; the path must not leak
            # into it as a parameter the model is asked to fill.
            self.assertNotIn(str(path), str(prompt))


if __name__ == "__main__":
    unittest.main(verbosity=2)
