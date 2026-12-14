"""One way to build a Conversation from a config, and one place it records itself.

A caller supplies only what is its own — the prompt, the output type, and any
deliberate override. Everything shared comes from the config, so a setting
cannot be added at one call site and forgotten at another. A conversation
labelled as detached records its messages, reasoning, result and failure on the
session log by construction, exactly as the rule judge needs and the eval
judge forgot.
"""

from __future__ import annotations

import unittest
from typing import Any, cast

from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import FunctionModel

from chat_workflow import MaxRetriesExceededError, conversation_from
from chat_workflow.session_log import SessionLog
from tests.conftest import FakeConfig, ScriptedModel, text_response


class Verdict(BaseModel):
    """A minimal structured result: what a judge returns."""

    value: str


ANSWER = text_response({"intent": "success", "result": {"value": "ok"}})


def make(**overrides):
    """A conversation on a scripted model, with the shared knobs from a fake config."""
    responses = overrides.pop("responses", [ANSWER])
    config = overrides.pop("config", FakeConfig())
    return conversation_from(
        config,
        prompt="p",
        output_type=Verdict,
        model_client=FunctionModel(ScriptedModel(responses)),
        **overrides,
    )


class TestConversationFromConfig(unittest.TestCase):
    def test_the_shared_knobs_come_from_the_config(self):
        config = FakeConfig()

        conversation = conversation_from(config, prompt="p", output_type=Verdict)

        self.assertEqual(conversation.model, config.model)
        self.assertEqual(conversation._provider, config.provider)
        self.assertEqual(conversation._output_retries, config.max_retries)
        self.assertEqual(conversation._transport_retries, config.max_retries)
        self.assertEqual(conversation._attempt_timeout_seconds, config.attempt_timeout_seconds)

    def test_thinking_is_requested_by_default(self):
        """The bug: an unknown gateway route reasons only when the effort is sent."""
        config = FakeConfig()
        config.provider = "openai"

        conversation = conversation_from(config, prompt="p", output_type=Verdict)

        settings = cast(dict[str, Any], conversation.model_settings())
        self.assertEqual(settings["openai_reasoning_effort"], "medium")

    def test_a_caller_may_turn_thinking_off(self):
        config = FakeConfig()
        config.provider = "openai"

        conversation = conversation_from(config, prompt="p", output_type=Verdict, thinking=False)

        settings = cast(dict[str, Any], conversation.model_settings())
        self.assertNotIn("openai_reasoning_effort", settings)

    def test_an_override_wins_over_the_config(self):
        config = FakeConfig()

        conversation = conversation_from(
            config,
            prompt="p",
            output_type=Verdict,
            temperature=0.0,
            model="judge-model",
        )

        self.assertEqual(conversation._temperature, 0.0)
        self.assertEqual(conversation.model, "judge-model")


class TestDetachedRecording(unittest.TestCase):
    def test_a_labelled_conversation_records_itself(self):
        log = SessionLog()
        conversation = make(detached_label="conversation judge", log=log)

        result = conversation.ask("rate this")

        self.assertEqual(result, Verdict(value="ok"))
        self.assertEqual(len(log.detached), 1)
        record = log.detached[0]
        self.assertEqual(record.label, "conversation judge")
        self.assertTrue(record.messages)
        self.assertIsNone(record.error)
        self.assertIsNotNone(record.duration_s)
        self.assertEqual(record.result, Verdict(value="ok"))
        self.assertEqual(record.usage.requests, 1)

    def test_a_failure_is_recorded(self):
        log = SessionLog()
        conversation = make(
            responses=[ModelResponse(parts=[])],
            output_retries=0,
            unusable_resends=1,
            detached_label="judge",
            log=log,
        )

        with self.assertRaises(MaxRetriesExceededError):
            conversation.ask("rate this")

        record = log.detached[0]
        self.assertIn("MaxRetriesExceededError", record.error or "")
        self.assertTrue(record.messages)

    def test_an_interrupted_call_is_recorded(self):
        """A cancelled or interrupted judge must still leave its failure on the record."""
        log = SessionLog()
        conversation = make(responses=[KeyboardInterrupt()], detached_label="judge", log=log)

        with self.assertRaises(KeyboardInterrupt):
            conversation.ask("rate this")

        record = log.detached[0]
        self.assertIn("KeyboardInterrupt", record.error or "")

    def test_an_unlabelled_conversation_records_nothing(self):
        log = SessionLog()
        conversation = make()

        conversation.ask("rate this")

        self.assertEqual(log.detached, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
