"""The fast question-count validator and its retry."""

import asyncio
import unittest
from types import SimpleNamespace

from pydantic_ai import ModelRetry

from chat_workflow.models import AgentIntent, Continue, Success
from chat_workflow.question_count import QuestionCount, QuestionCountSettings


class _Completions:
    def __init__(self, content: str | Exception) -> None:
        self.content = content
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.content, Exception):
            raise self.content
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
        )


class _Client:
    def __init__(self, content: str | Exception) -> None:
        self.completions = _Completions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def _validator(content: str | Exception) -> QuestionCount:
    return QuestionCount(
        QuestionCountSettings(model="openrouter/google/gemini-3.5-flash-lite"),
        client=_Client(content),
    )


class TestQuestionCount(unittest.TestCase):
    def test_the_wire_model_id_drops_the_provider_prefix(self):
        self.assertEqual(_validator("1").model, "google/gemini-3.5-flash-lite")

    def test_counts_the_integer(self):
        self.assertEqual(asyncio.run(_validator("2").count("Does that sound right? Where?")), 2)

    def test_empty_text_is_zero_without_a_model_call(self):
        client = _Client("2")
        validator = QuestionCount(
            QuestionCountSettings(model="openrouter/google/gemini-3.5-flash-lite"),
            client=client,
        )

        self.assertEqual(asyncio.run(validator.count("   ")), 0)
        self.assertEqual(client.completions.calls, [])

    def test_a_non_integer_fails_open(self):
        self.assertIsNone(asyncio.run(_validator("many").count("Who?")))

    def test_a_classifier_error_fails_open(self):
        self.assertIsNone(asyncio.run(_validator(RuntimeError("down")).count("Who?")))

    def test_a_continue_with_two_asks_raises_model_retry(self):
        answer = Continue(
            intent=AgentIntent.CONTINUE,
            message="The agenda is one material. Where does it come from?",
        )

        with self.assertRaises(ModelRetry) as raised:
            asyncio.run(_validator("2").validate(answer))
        self.assertIn("Keep all statements, answers and acknowledgements", str(raised.exception))

    def test_the_validator_sees_the_message_and_the_question(self):
        client = _Client("2")
        validator = QuestionCount(
            QuestionCountSettings(model="openrouter/google/gemini-3.5-flash-lite"),
            client=client,
        )
        answer = Continue(
            intent=AgentIntent.CONTINUE,
            message="The agenda is one material. Where does it come from?",
        )

        with self.assertRaises(ModelRetry):
            asyncio.run(validator.validate(answer))

        sent = client.completions.calls[-1]["messages"][-1]["content"]
        self.assertIn("The agenda is one material.", sent)
        self.assertIn("Where does it come from?", sent)

    def test_one_ask_passes(self):
        answer = Continue(
            intent=AgentIntent.CONTINUE,
            message="Where does it come from?",
        )

        self.assertIs(asyncio.run(_validator("1").validate(answer)), answer)

    def test_a_success_is_not_checked(self):
        answer = Success[int](intent=AgentIntent.SUCCESS, result=1)

        self.assertIs(asyncio.run(_validator("2").validate(answer)), answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
