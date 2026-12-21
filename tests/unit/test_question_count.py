"""The fast question-count validator and its retry.

The classifier is an ordinary detached Conversation: every outcome — count 0
or 1 (pass), count >1 (retry), malformed output, transport failure — leaves a
record with its messages, thinking, result or error, duration and usage.
"""

import asyncio
import unittest

from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from chat_workflow import Conversation
from chat_workflow.models import AgentIntent, Continue, Success
from chat_workflow.question_count import QuestionCount, QuestionCountResult, QuestionCountSettings
from chat_workflow.session_log import SessionLog
from chat_workflow.transcript import TranscriptView, render
from chat_workflow.turn_budget import TurnBudget
from tests.conftest import FakeConfig, ScriptedModel

TWO_ASKS = "Does that sound right? Where does that come from?"
ONE_ASK = "Where does that come from?"


def _count(count: int) -> dict:
    return {"intent": "success", "result": {"count": count}}


def _validator(responses: list, *, config: FakeConfig | None = None) -> tuple[QuestionCount, ScriptedModel]:
    config = config or FakeConfig()
    script = ScriptedModel(responses)
    config.model_client = FunctionModel(script)
    validator = QuestionCount(QuestionCountSettings(), config)
    return validator, script


class TestQuestionCount(unittest.TestCase):
    def test_the_classifier_prompt_identifies_its_role(self):
        self.assertIn("You are a classifier, not a conversational assistant.", QuestionCount.PROMPT)
        self.assertIn("do not reply to it or continue the conversation.", QuestionCount.PROMPT)

    def test_the_classifier_uses_the_configured_gateway_route(self):
        config = FakeConfig()
        config.provider = "openai"
        config.model = "openai/dynamic/fallback2"
        config.api_base = "https://gateway.example/v1"
        config.api_key_env = "OPENAI_API_KEY"
        validator = QuestionCount(QuestionCountSettings(), config)

        conversation = validator._conversation()

        self.assertEqual(conversation.model, "openai/dynamic/fallback2")
        self.assertEqual(conversation._provider, "openai")
        self.assertEqual(conversation._api_base, "https://gateway.example/v1")
        self.assertEqual(conversation._api_key_env, "OPENAI_API_KEY")

    def test_empty_text_is_zero_without_a_model_call_or_record(self):
        validator, script = _validator([_count(2)])
        log = SessionLog()

        with SessionLog.use(log):
            count = asyncio.run(validator.count("   "))

        self.assertEqual(count, 0)
        self.assertEqual(script.calls, [])
        self.assertEqual(log.detached, [])

    def test_one_ask_passes_and_records_its_result(self):
        validator, _ = _validator([_count(1)])
        log = SessionLog()
        answer = Continue(intent=AgentIntent.CONTINUE, message=ONE_ASK)

        with SessionLog.use(log):
            result = asyncio.run(validator.validate(answer))

        self.assertIs(result, answer)
        self.assertEqual(len(log.detached), 1)
        record = log.detached[0]
        self.assertEqual(record.label, "question count")
        self.assertEqual(record.result, QuestionCountResult(count=1))
        self.assertIsNone(record.error)
        self.assertAlmostEqual(record.usage.requests, 1)
        self.assertGreater(record.usage.total_tokens, 0)
        self.assertIsNotNone(record.duration_s)
        self.assertIn(ONE_ASK, render(record.messages, view=TranscriptView.AUDIT))

    def test_two_asks_raise_model_retry_and_record_the_count(self):
        validator, _ = _validator([_count(2)])
        log = SessionLog()
        answer = Continue(intent=AgentIntent.CONTINUE, message=TWO_ASKS)

        with SessionLog.use(log), self.assertRaises(ModelRetry) as raised:
            asyncio.run(validator.validate(answer))

        self.assertIn("Keep all statements, answers and acknowledgements", str(raised.exception))
        record = log.detached[0]
        self.assertEqual(record.result, QuestionCountResult(count=2))
        self.assertIsNone(record.error)
        self.assertIn(TWO_ASKS, render(record.messages, view=TranscriptView.AUDIT))

    def test_the_classifier_thinking_is_kept(self):
        thinking = ModelResponse(
            parts=[
                ThinkingPart("There is a confirmation and a second question."),
                ToolCallPart("success", {"intent": "success", "result": {"count": 2}}),
            ]
        )
        validator, _ = _validator([thinking])
        log = SessionLog()

        with SessionLog.use(log):
            count = asyncio.run(validator.count(TWO_ASKS))

        self.assertEqual(count, 2)
        record = log.detached[0]
        rendered = render(record.messages, view=TranscriptView.AUDIT, result=record.result)
        self.assertIn("There is a confirmation and a second question.", rendered)
        self.assertIn('"count": 2', rendered)

    def test_malformed_output_fails_open_and_records_the_error(self):
        validator, _ = _validator([{"intent": "success", "result": {"answer": "many"}}])
        log = SessionLog()

        with SessionLog.use(log):
            count = asyncio.run(validator.count(ONE_ASK))

        self.assertIsNone(count)
        record = log.detached[0]
        self.assertIsNone(record.result)
        self.assertIn("MaxRetriesExceededError", record.error or "")
        self.assertIn("count", record.error or "")
        self.assertTrue(record.messages)
        self.assertGreater(record.usage.requests, 0)

    def test_a_classifier_failure_fails_open_and_records_the_error(self):
        validator, _ = _validator([RuntimeError("classifier down")])
        log = SessionLog()

        with SessionLog.use(log):
            count = asyncio.run(validator.count(ONE_ASK))

        self.assertIsNone(count)
        record = log.detached[0]
        self.assertEqual(record.error, "RuntimeError: classifier down")
        self.assertIsNone(record.result)
        self.assertIsNotNone(record.duration_s)

    def test_a_success_is_not_checked_or_recorded(self):
        validator, script = _validator([_count(2)])
        log = SessionLog()
        answer = Success[int](intent=AgentIntent.SUCCESS, result=1)

        with SessionLog.use(log):
            result = asyncio.run(validator.validate(answer))

        self.assertIs(result, answer)
        self.assertEqual(script.calls, [])
        self.assertEqual(log.detached, [])

    def test_the_classifier_call_does_not_consume_the_session_budget(self):
        config = FakeConfig()
        validator, _ = _validator([_count(2)], config=config)
        outer_script = ScriptedModel(
            [
                {"intent": "continue", "message": TWO_ASKS},
                {"intent": "success", "result": {"value": "done"}},
            ]
        )
        budget = TurnBudget(max_turns=2)
        conversation: Conversation = Conversation(
            model="scripted-model",
            provider="openai",
            prompt="Test instructions",
            output_type=dict,
            model_client=FunctionModel(outer_script),
            question_validator=validator,
            budget=budget,
        )
        log = SessionLog()

        with SessionLog.use(log):
            turn = conversation.send("start")

        self.assertEqual(turn.output.intent, AgentIntent.SUCCESS)
        self.assertEqual(budget.turn_count, 2)
        self.assertEqual(len(log.detached), 1)
        self.assertEqual(log.detached[0].result, QuestionCountResult(count=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
