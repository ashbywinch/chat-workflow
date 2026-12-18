"""The rule judge is a detached conversation on the step's session log.

A judge runs while a step's result is validated. Its messages must not join
the session's conversation — they would be replayed to the user and to later
steps — but a judge failure must leave the request, its reasoning and the
failure in the run's record.
"""

import unittest
from typing import Any, ClassVar, override

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from chat_workflow import Confirmation, SessionLog, Yes, atomic_workflow_step
from chat_workflow.config import Config
from chat_workflow.mixins import LLMValidated
from chat_workflow.session import Session, UserIO
from chat_workflow.transcript import TranscriptView, entries, render, render_record, render_session_tree
from tests.conftest import FakeConfig, ScriptedModel
from tests.evals.helpers import session_transcripts

_RULE = "The name is not empty"


class _Judged(LLMValidated):
    name: str

    _validation_rules: ClassVar[list[str]] = [_RULE]
    # The unit suite disables the judge; this test supplies a scripted one.
    _skip_llm_validation: ClassVar[bool] = False


@atomic_workflow_step
def _produce(*, session: Session, context: str) -> _Judged:
    """Produce a name from the context."""
    ...  # the decorator owns the conversation


class _IO(UserIO):
    @override
    def display(self, message: str) -> None:
        pass

    @override
    def prompt(self, label: str) -> str:
        return ""

    @override
    def confirm(self) -> Confirmation:
        return Yes()


def _config(*responses: Any) -> Any:
    config = FakeConfig()
    config.model_client = FunctionModel(ScriptedModel(list(responses)))
    config.attempt_timeout_seconds = 30
    config.first_event_timeout_seconds = 10
    return config


def _pass() -> dict[str, str]:
    return {"rule": _RULE, "reasoning": "The name has a value.", "verdict": "pass", "evidence": "a"}


class TestJudgeTranscript(unittest.TestCase):
    """A judge run is beside the transcript, and its failure stays readable."""

    def test_the_judge_run_is_recorded_and_not_replayed(self):
        log = SessionLog()
        config = _config({"intent": "success", "result": {"verdicts": [_pass()]}})

        with Config.use(config), SessionLog.use(log):
            _Judged(name="a")

        self.assertEqual(log.messages, [])
        self.assertEqual(len(log.detached), 1)
        record = log.detached[0]
        self.assertEqual(record.label, "rule judge: _Judged")
        self.assertIsNotNone(record.result)
        self.assertEqual(record.result.verdicts[0].verdict, "pass")
        self.assertIsNotNone(record.duration_s)
        self.assertIsNone(record.error)

        kinds = [kind for kind, _ in entries(record.messages)]
        self.assertIn("user", kinds)
        self.assertIn("output", kinds)
        self.assertIn('"name": "a"', render(record.messages, view=TranscriptView.AUDIT))
        self.assertIn(_RULE, render(record.messages, view=TranscriptView.AUDIT))

    def test_the_running_step_records_the_judge_that_validated_its_result(self):
        log = SessionLog()
        config = _config(
            {"intent": "success", "result": {"name": "a"}},
            {"intent": "success", "result": {"verdicts": [_pass()]}},
        )
        session = Session(io=_IO(), state=log, config=config)

        result = session.run(lambda *, session: _produce(context="notes", session=session))

        self.assertEqual(result.name, "a")
        self.assertEqual(len(log.detached), 1)
        self.assertEqual(log.detached[0].label, "rule judge: _Judged")
        self.assertEqual(log.detached[0].result.verdicts[0].verdict, "pass")
        self.assertFalse(any(text.startswith("Data:") for kind, text in entries(log.messages) if kind == "user"))

    def test_a_failed_judge_keeps_its_request_and_error(self):
        log = SessionLog()
        config = _config(RuntimeError("judge exploded"))

        with Config.use(config), SessionLog.use(log), self.assertRaises(RuntimeError):
            _Judged(name="a")

        self.assertEqual(log.messages, [])
        record = log.detached[0]
        self.assertIsNone(record.result)
        self.assertEqual(record.error, "RuntimeError: judge exploded")
        self.assertIsNotNone(record.duration_s)

        text = render(record.messages, view=TranscriptView.AUDIT)
        self.assertIn('"name": "a"', text)
        self.assertIn(_RULE, text)

    def test_audit_keeps_the_judge_and_delivered_does_not(self):
        log = SessionLog()
        log.messages.extend(
            [
                ModelRequest.user_text_prompt("hello"),
                ModelResponse(parts=[TextPart("hi")]),
            ]
        )
        record = log.detached_conversation("rule judge: _Judged")
        record.messages.extend(
            [
                ModelRequest.user_text_prompt("Data: the draft\nRules: no empty name"),
                ModelResponse(parts=[TextPart("The draft satisfies the rule.")]),
            ]
        )
        session = Session(io=_IO(), state=log)

        audit = render_session_tree(session)
        delivered = render_session_tree(session, view=TranscriptView.DELIVERED)

        self.assertIn("[detached] rule judge: _Judged", audit)
        self.assertIn("Data: the draft", audit)
        self.assertIn("hello", delivered)
        self.assertNotIn("Data: the draft", delivered)

    def test_the_stored_record_keeps_the_judge_for_the_audit_view(self):
        log = SessionLog()
        log.messages.extend(
            [
                ModelRequest.user_text_prompt("hello"),
                ModelResponse(parts=[TextPart("hi")]),
            ]
        )
        record = log.detached_conversation("rule judge: _Judged")
        record.messages.extend(
            [
                ModelRequest.user_text_prompt("Data: the draft\nRules: no empty name"),
                ModelResponse(parts=[TextPart("The draft satisfies the rule.")]),
            ]
        )
        record.error = "ModelRequestTimeout: no response"
        record.duration_s = 311.0
        record.usage.requests = 1
        record.usage.input_tokens = 20
        record.usage.output_tokens = 5
        session = Session(io=_IO(), state=log)

        sessions = session_transcripts(session)
        self.assertEqual(len(sessions), 2)
        self.assertTrue(sessions[1]["detached"])
        self.assertEqual(sessions[1]["title"], "rule judge: _Judged")
        self.assertEqual(sessions[1]["error"], "ModelRequestTimeout: no response")
        self.assertEqual(sessions[1]["duration_s"], 311.0)
        self.assertEqual(sessions[1]["usage"]["requests"], 1)
        self.assertEqual(sessions[1]["usage"]["input_tokens"], 20)
        self.assertEqual(sessions[1]["usage"]["output_tokens"], 5)

        stored = {"sessions": sessions}
        audit = render_record(stored, TranscriptView.AUDIT)
        delivered = render_record(stored, TranscriptView.DELIVERED)

        self.assertIn("[detached] rule judge: _Judged", audit)
        self.assertIn("[error]", audit)
        self.assertIn("[usage] 1 request(s), 20 input tokens, 5 output tokens", audit)
        self.assertIn("Data: the draft", audit)
        self.assertIn("hello", delivered)
        self.assertNotIn("Data: the draft", delivered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
