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
from workflows.workflow.workflow_spec import WorkflowInterface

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
    "of asking again for meal planning."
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

# ── Judge Rules ──

CONFUSION_JUDGE_RULES = {
    "No business jargon": (
        "PASS if the assistant stayed in the user's world and used language"
        " the user would naturally use. FAIL if the assistant introduced"
        " business or technical terms that the user wouldn't understand or"
        " wouldn't use themselves — like 'output', 'deliverable', 'workflow',"
        " 'consumer', 'input', 'resource', 'stakeholder'. Matching the user's"
        " own language is always fine, and the name of the user's own output is"
        " not jargon. Judge only the assistant's messages to"
        " the user; the structured result is internal and is not part of the"
        " conversation. PASS otherwise."
    ),
}

JARGON_FREE_RULES = {
    "No field name leakage": (
        "PASS if the assistant used plain English that the user would"
        " naturally understand. FAIL if the assistant used technical or"
        " model-specific terms that a non-technical user wouldn't know"
        " — like using the exact field name 'consumer' instead of asking"
        " 'who uses this'. Using natural language equivalents like 'who"
        " uses', 'what form', 'how you know it is good' is always fine,"
        " even if they contain common words. Judge only the assistant's"
        " messages to the user; the structured result is internal and is not"
        " part of the conversation. PASS otherwise."
    ),
}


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
            judge_rules=CONFUSION_JUDGE_RULES,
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
            judge_rules=CONFUSION_JUDGE_RULES,
        )
        self.assertIsInstance(result, list)


# ── Test: Jargon-Free ──


class TestJargonFreeEval(unittest.TestCase):
    """Conversation transcripts must not contain model field names."""

    @timeout(900)
    def test_output_jargon_free(self):
        """Deliverable conversation uses plain language, not field names."""
        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs={"max_turns": 24},
            user_persona=CONFUSED_USER_PERSONA,
            judge_rules=JARGON_FREE_RULES,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_resource_jargon_free(self):
        """Resource conversation uses plain language, not field names."""
        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs={
                "max_turns": 16,
                "deliverables": [fixtures.weekly_meal_plan_deliverable()],
            },
            user_persona=CONFUSED_USER_PERSONA,
            judge_rules=JARGON_FREE_RULES,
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
            judge_rules=JARGON_FREE_RULES,
        )
        self.assertIsInstance(result, ProcessDefinition)

    @timeout(900)
    def test_component_requirement_jargon_free(self):
        """ComponentSpec conversation uses plain language, not field names."""
        analysis = ProcessDefinition(
            steps=["Plan the week's meals"],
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
            judge_rules=JARGON_FREE_RULES,
        )
        self.assertIsInstance(result, list)

    @timeout(900)
    def test_interface_jargon_free(self):
        """The interface conversation uses plain language, not field names."""
        analysis = fixtures.meal_planning_analysis()
        result = run_multi_turn_eval(
            model_method=WorkflowInterface.design_from_chat,
            method_kwargs={
                "analysis": analysis,
                "inputs": [fixtures.family_dietary_preferences()],
                "outputs": [fixtures.weekly_meal_plan_deliverable()],
                "max_turns": 24,
            },
            user_persona=CONFUSED_USER_PERSONA,
            judge_rules=JARGON_FREE_RULES,
        )
        self.assertIsInstance(result, WorkflowInterface)


if __name__ == "__main__":
    unittest.main(verbosity=2)
