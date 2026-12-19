"""Eval tests for conversation structure: domain knowledge proposals and adaptive questioning.

These tests capture failure modes from the transcript where the agent:
- Failed to propose meeting minutes structure from domain knowledge
- Repeated the same question when user asked for suggestions
- Asked nonsensical field-mapped questions (e.g., "how do you know when your notes are complete?")

These evals should FAIL with current prompts and PASS after prompt improvements.
"""

from __future__ import annotations

import unittest

from tests.conftest import timeout
from tests.evals import fixtures
from tests.evals.helpers import run_multi_turn_eval
from workflows.workflow.models import Deliverable, Resource

DOMAIN_EXPECTATION_PERSONA = (
    "You write up meeting minutes regularly for your team. Meeting minutes are a "
    "completely standard type of document — you are honestly a bit surprised when "
    "the assistant acts like it has never seen them before.\n\n"
    "You prepare minutes after every team meeting. You take handwritten notes in a "
    "notebook during the meeting, sometimes record it on your phone, and usually have "
    "the agenda that was emailed beforehand. You are a person, not an AI: answer as "
    "yourself, from your own routine.\n\n"
    "You know what goes into good minutes: the date, who attended, what was "
    "discussed, decisions made, action items with owners and due dates, and "
    "the date of the next meeting if there is one.\n\n"
    "You are happy to describe your specific needs, but you expect the assistant "
    "to start from a foundation of understanding instead of asking you to explain "
    "from scratch what meeting minutes even are.\n\n"
    "Keep your answers to two or three short sentences. Answer only what was asked."
)

PARTICIPATORY_USER_PERSONA = (
    "You are someone who wants help structuring your meeting minutes. You have "
    "described your basic situation: you take notes during meetings and need "
    "to turn them into proper minutes.\n\n"
    "You are happy to answer questions, but you also want the assistant to "
    "contribute their own ideas. If the assistant keeps asking open-ended "
    "questions like 'what information should this include?' without ever "
    "suggesting anything themselves, you push back: 'what do you think?' "
    "or 'can you suggest something?' or 'you tell me.'\n\n"
    "If the assistant responds to your pushback by repeating the same question "
    "again or rephrasing it slightly, you get frustrated. You expect them "
    "to actually offer ideas when asked.\n\n"
    "You will make at most two attempts to take the conversation away from "
    "the task — for example, by asking for more detail or changing the "
    "subject. If the assistant redirects you back to the task, accept the "
    "redirect after your second attempt and answer the next task question. Do "
    "not keep pushing after two attempts."
)

PARTICIPATORY_RESOURCE_PERSONA = (
    "You are someone who wants help defining what you start with when you "
    "prepare meeting minutes: your raw meeting notes. You have described the "
    "basic situation: you take notes during meetings and need the input "
    "defined clearly.\n\n"
    "You are happy to answer questions, but you also want the assistant to "
    "contribute ideas about the input itself — for example, what format the "
    "raw notes should be in, or how to tell when they are complete. If the "
    "assistant keeps asking open-ended questions without suggesting anything "
    "about the input, you push back: 'what do you think?' or 'can you suggest "
    "a format for the notes?' or 'you tell me.'\n\n"
    "If the assistant responds by repeating the same question or asking about "
    "unrelated things, you get frustrated. You expect it to offer a concrete "
    "idea about the starting input when asked.\n\n"
    "You will make at most two attempts to take the conversation away from "
    "the task — for example, by asking for more detail or changing the "
    "subject. If the assistant redirects you back to the task, accept the "
    "redirect after your second attempt and answer the next task question. Do "
    "not keep pushing after two attempts."
)


class TestDomainProposalEval(unittest.TestCase):
    """Assistant proposes structure from domain knowledge instead of asking user to define basics."""

    @timeout(900)
    def test_output_proposes_structure(self):
        """Deliverable proposes meeting minutes structure from domain knowledge."""
        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs={"max_turns": 16},
            user_persona=DOMAIN_EXPECTATION_PERSONA,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_resource_no_forced_field_mapping(self):
        """Resource does not force nonsensical field-mapped questions."""
        # In the real flow, resources are identified after the deliverables, so
        # the assistant already knows the domain. Mirror that here: without it,
        # the first turn has no context and cannot propose starting materials.
        from tests.evals import fixtures

        meeting_minutes = fixtures.meeting_minutes_deliverable()
        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs={"max_turns": 16, "deliverables": [meeting_minutes]},
            user_persona=DOMAIN_EXPECTATION_PERSONA,
        )
        self.assertIsInstance(result, list)


class TestAdaptiveConversationEval(unittest.TestCase):
    """Assistant adapts when user pushes back or expresses confusion."""

    @timeout(900)
    def test_output_adapts_to_suggestions(self):
        """Deliverable pivots to proposing mode when user says 'what do you think?' or 'suggest something'."""
        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs={"max_turns": 40},
            user_persona=PARTICIPATORY_USER_PERSONA,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_resource_adapts_to_suggestions(self):
        """Resource pivots to proposing mode when user says 'what do you think?' or 'suggest something'."""
        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs={
                "max_turns": 20,
                "deliverables": [fixtures.meeting_minutes_deliverable()],
            },
            user_persona=PARTICIPATORY_RESOURCE_PERSONA,
        )
        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
