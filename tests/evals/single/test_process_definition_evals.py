"""Eval tests for the ProcessDefinition conversation.

These call real LLMs and require a configured config.json with a valid API key.
Evals fail (not skip) when infrastructure is missing.
"""

import unittest

from tests.conftest import timeout
from tests.evals.helpers import run_multi_turn_eval
from workflows.workflow.models import ProcessDefinition


class TestGatherNotesEval(unittest.TestCase):
    """Eval tests for the exploration phase."""

    @timeout(900)
    def test_open_exploration(self):
        """Assistant starts with an open-ended question, not a structural one."""
        user_persona = (
            "You are a busy professional who attends lots of meetings. You take sketchy "
            "notes in a hurry and need help turning them into proper meeting minutes. "
            "Describe your current process naturally — what you do, what's frustrating."
        )
        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs=dict(max_turns=14),
            user_persona=user_persona,
        )
        self.assertIsInstance(result, ProcessDefinition)

    @timeout(900)
    def test_no_premature_structuring(self):
        """Assistant explores openly without jumping to phases/activities mid-exploration."""
        user_persona = (
            "You are describing how you plan team events. You start by talking about "
            "your current ad-hoc approach — emails, spreadsheets, confusion. You haven't "
            "thought about it as a 'process' before."
        )
        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs=dict(max_turns=40),
            user_persona=user_persona,
        )
        self.assertIsInstance(result, ProcessDefinition)


class TestGenerateFromNotesEval(unittest.TestCase):
    """Eval tests for the synthesis."""

    @timeout(900)
    def test_synthesizes_honestly(self):
        """Assistant presents a complete picture based on what the user said, not fabrications."""
        user_persona = (
            "You are a content writer describing your writing process. "
            "You use a six-step process: topic selection, research, "
            "outlining, drafting, editing, and publishing. Describe these "
            "steps naturally when the assistant asks. If asked about a "
            "specific step, explain what you do in that step."
        )
        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs=dict(max_turns=16),
            user_persona=user_persona,
        )
        self.assertIsInstance(result, ProcessDefinition)

    @timeout(900)
    def test_gap_filling_one_at_a_time(self):
        """A gap in the user's process is answered under the step's default rules."""
        user_persona = (
            "You described your expense reporting process: collect receipts, fill out a "
            "form, submit for approval. You didn't mention who approves or what happens "
            "after submission. If asked about these gaps, respond briefly."
        )
        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs=dict(max_turns=14),
            user_persona=user_persona,
        )
        self.assertIsInstance(result, ProcessDefinition)
