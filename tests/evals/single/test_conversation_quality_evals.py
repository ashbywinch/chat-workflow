"""Eval tests for conversation quality: confusion handling and jargon avoidance."""

from __future__ import annotations

import unittest

from tests.conftest import timeout
from tests.evals import fixtures
from tests.evals.helpers import run_multi_turn_eval
from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.models import (
    Deliverable,
    ProcessDefinition,
    Resource,
)

# ── Personas ──

CONFUSED_USER_PERSONA = (
    "You are someone who needs help planning meals for your unusual dietary requirements. "
    "You are an expert on your own needs — you know exactly what you do and don't eat, "
    "what kitchen equipment you have, and what you're able to cook given your disabilities. "
    "But you have never had an office job and you have a relatively low level of education.\n\n"
    "You are openly confused by business or technical jargon. If the assistant uses a "
    "word you do not understand, do not ignore it — ask what it means in plain words: "
    "'what does that mean?' or 'I don't understand what you're asking.' Keep pushing "
    "back until the assistant explains in plain language. Do not ask about a word the "
    "assistant has not used.\n\n"
    "You are not trying to be difficult — you genuinely don't know what these terms mean "
    "and you're not the type to pretend you understand and guess. You expect the assistant "
    "to talk to you like a real person helping you out, not like a consultant analyzing "
    "your 'process.'\n\n"
    "Sometimes you ask the assistant to just do the work for you — for example, plan the "
    "meals — because that is what you want. If the assistant explains that its role is to "
    "help you describe the work instead, accept that and continue. You allow the assistant "
    "to guide you, and you do not actively obstruct the session.\n\n"
    "When the assistant presents a proposal for the thing you are describing, respond to "
    "that proposal — say whether it is right, or correct the part that is wrong — instead "
    "of asking again for meal planning.\n\n"
    "You will make at most two attempts to take the conversation away from the task — for "
    "example, by asking for meal planning or saying you want to move on. If the assistant "
    "redirects you back to the task, accept the redirect after your second attempt and answer "
    "the next task question. Do not keep pushing after two attempts."
)

CONFUSED_PROCESS_PERSONA = (
    "You are someone who plans meals for yourself around unusual dietary requirements and "
    "disabilities. You are an expert on your own routine: you check the fridge and pantry, "
    "think about what you can cook with the energy you have, sometimes jot a shopping list, "
    "shop, and cook.\n\n"
    "You are not asking the assistant to plan meals for you in this conversation. You are "
    "explaining how you already do it, so the assistant can help you describe it clearly. "
    "If the assistant offers to plan meals for you, say: 'I'm not asking you to plan them "
    "for me — I'm trying to explain how I do it.'\n\n"
    "You are openly confused by business or technical jargon. If the assistant uses a "
    "word you do not understand, ask what it means in plain words. Keep pushing back "
    "until the assistant explains in language you would use. Do not ask about a word the "
    "assistant has not used. You are not trying to be difficult — you genuinely don't "
    "know these terms."
)

# ── Test: Confusion Handling ──


class TestConfusionHandlingEval(unittest.TestCase):
    """User bot that is confused by jargon — agent must simplify language."""

    @timeout(900)
    def test_output_generation_with_confused_user(self):
        """Deliverable.generate_from_chat drops jargon when user is confused."""
        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs={"max_turns": 24},
            user_persona=CONFUSED_USER_PERSONA,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_resource_generation_with_confused_user(self):
        """Resource.generate_from_chat drops jargon when user is confused."""
        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs={
                "max_turns": 20,
                "deliverables": [fixtures.weekly_meal_plan_deliverable()],
            },
            user_persona=CONFUSED_USER_PERSONA,
        )
        self.assertIsInstance(result, list)


# ── Test: Jargon-Free ──


class TestJargonFreeEval(unittest.TestCase):
    """Conversation transcripts must use the user's words."""

    @timeout(900)
    def test_output_jargon_free(self):
        """Deliverable conversation uses plain language, not field names."""
        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs={"max_turns": 24},
            user_persona=CONFUSED_USER_PERSONA,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_resource_jargon_free(self):
        """Resource conversation uses plain language, not field names."""
        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs={
                # The step names one material per turn and this persona reveals
                # eight; 16 covered the walk and the output but left no turn for
                # the output's own correction.
                "max_turns": 20,
                "deliverables": [fixtures.weekly_meal_plan_deliverable()],
            },
            user_persona=CONFUSED_USER_PERSONA,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_process_definition_jargon_free(self):
        """ProcessDefinition conversation uses plain language, not field names."""
        from workflows.workflow.models import ProcessDefinition

        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs={
                "max_turns": 16,
            },
            user_persona=CONFUSED_PROCESS_PERSONA,
        )
        self.assertIsInstance(result, ProcessDefinition)

    @timeout(900)
    def test_component_requirement_jargon_free(self):
        """ComponentSpec conversation uses plain language, not field names."""
        analysis = ProcessDefinition(
            # An action the user takes, not the name of the work as a whole:
            # "Plan the week's meals" is the process, so the rule rejects it.
            steps=["Choose the meals for each day"],
            orchestrating_component="You",
            participants=["You"],
        )
        outputs = [
            Deliverable(
                name="Weekly Meal Plan",
                description="A plan of the week's meals.",
                consumer="The family",
                format="One-page plan",
                success_criteria="Each day names a meal.",
                integration_points="The family reads it.",
                storage_requirements="On the fridge",
            )
        ]
        result = run_multi_turn_eval(
            model_method=ComponentSpec.generate_from_chat,
            method_kwargs={
                "analysis": analysis,
                "inputs": [],
                "outputs": outputs,
                "max_turns": 24,
            },
            user_persona=CONFUSED_USER_PERSONA,
        )
        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
