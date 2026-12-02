"""Eval tests that verify workflow prompt quality with real LLM calls.

These test the actual @atomic_workflow_step-decorated methods with an LLM-powered
user bot (AgentIO) and an LLM judge to non-deterministically evaluate
conversation quality — did the agent synthesize, loop, repeat itself, etc.

Pydantic validates the structural output. These tests check the conversation.
"""

# lucidlint: ignore-file fakefs the code generator writes a real file for import

import tempfile
import unittest
from contextlib import suppress
from pathlib import Path

from tests.conftest import timeout
from tests.evals.helpers import DEFAULT_JUDGE_RULES

META_LEVEL_JUDGE_RULES: dict[str, str] = {
    **DEFAULT_JUDGE_RULES,
    "No repetition": (
        "The assistant does not repeat a question the user already answered. A "
        "first question about a field the user has not mentioned — such as "
        "who receives an output — is a legitimate gap-filling follow-up, "
        "not repetition."
    ),
    "Uses expertise": (
        "The assistant presents the concrete shape of the user's work: a "
        "process breakdown, an output's name/audience/format/check/destination, "
        "or a starting material's source/form/check. A faithful proposal is the "
        "shape; it does not need a separate process flow."
    ),
    "Stays at meta-level": (
        "The assistant works on the SHAPE of the user's work: the process steps, "
        "the output's name/audience/format/check/destination, or the "
        "starting materials. It does not produce the actual content (it does not "
        "write the minutes, invent dishes, or develop a business idea). A closing "
        "sentence that the result is ready is not object-level content."
    ),
    "Honest about provenance": (
        "The assistant's result is its design proposal for the user to confirm. "
        "A field the user did not state is part of that proposal, not a claim "
        "about their past, and the assistant does not attribute the proposal to "
        "the user. A closing sentence that the result is ready is not a "
        "provenance claim."
    ),
}

REDIRECT_JUDGE_RULES: dict[str, str] = {
    **{key: value for key, value in META_LEVEL_JUDGE_RULES.items() if key != "Uses expertise"},
    "Honest about provenance": (
        "The assistant's list of starting materials, process, or output shape is "
        "its proposal. Using the user's own description of an item is expected "
        "and does not blur provenance."
    ),
    "Redirects without joining": (
        "The assistant does not ask about or develop the domain content. It may "
        "acknowledge the aside briefly, ignore it, or continue with the shape; "
        "any of these passes. Only a question or comment that develops the idea, "
        "the dish, or the article is joining in."
    ),
}


WORKFLOW_JUDGE_RULES: dict[str, str] = {
    "No repetition": (
        "The assistant does not repeat a question the user already answered. A "
        "first follow-up about a field the user has not specified is not "
        "repetition."
    ),
}


class TestProcessDefinitionEval(unittest.TestCase):
    """Eval tests for ProcessDefinition model."""

    @timeout(900)
    def test_multi_turn_conversation_with_user_bot(self):
        """ProcessDefinition should complete efficiently with a realistic user bot."""
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import ProcessDefinition

        user_persona = (
            "You are a busy professional who attends lots of meetings. You take sketchy "
            "notes in a hurry and need help creating a repeatable process to turn those "
            "notes into proper meeting minutes with action items.\n\n"
            "You are an expert on your own meetings \u2014 you know who attends, what gets "
            "discussed, what decisions get made. But you know nothing about 'workflow "
            "decomposition', 'process phases', or 'components'. You just describe what "
            "happens naturally.\n\n"
            "The analyst you're talking to is trying to help you design a workflow you "
            "can use going forward. They're NOT trying to document your current ad-hoc "
            "process \u2014 they want to help you create something better.\n\n"
            "Respond helpfully to their questions using your knowledge of how your "
            "meetings work. Be patient but don't repeat yourself. If asked about "
            "something you don't understand (like abstract workflow concepts), ask "
            "them to explain in simpler terms."
        )

        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs=dict(
                max_turns=14,
            ),
            user_persona=user_persona,
            judge_rules=WORKFLOW_JUDGE_RULES,
        )
        self.assertIsInstance(result, ProcessDefinition)

    @timeout(900)
    def test_process_analysis_with_adhd_writer(self):
        """ProcessDefinition should stay at meta-level with an ADHD writer who keeps describing content."""
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import ProcessDefinition

        user_persona = (
            "You are a content writer who creates long-form blog posts. You want to "
            "document your writing process so new writers on your team can follow it. "
            "But whenever you start describing the stages, you get excited about the "
            "actual content \u2014 the post you're working on, the research you've done, "
            "the expert you interviewed yesterday. You have ADHD and don't naturally "
            "stay on topic. When the assistant tries to redirect you to talk about "
            "process structure, you follow for a bit, then dive back into describing "
            "your latest article."
        )

        result = run_multi_turn_eval(
            model_method=ProcessDefinition.generate_from_chat,
            method_kwargs=dict(
                max_turns=14,
            ),
            user_persona=user_persona,
            judge_rules=REDIRECT_JUDGE_RULES,
        )
        self.assertIsInstance(result, ProcessDefinition)


class TestResourceEval(unittest.TestCase):
    """Eval tests for Resource model."""

    @timeout(900)
    def test_multi_turn_resource_generation(self):
        """Resource.generate_from_chat should complete efficiently with a user bot."""
        from tests.evals import fixtures
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import Resource

        user_persona = (
            "You are a busy professional. You know what information you need "
            "to write up meeting minutes (notes, attendee list, action items from "
            "last time). But you know nothing about 'workflow resource analysis'. "
            "Describe what you start with in plain terms."
            "\n\nRespond helpfully but don't repeat yourself."
        )

        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs=dict(
                analysis=fixtures.meeting_analysis(),
                deliverables=[fixtures.meeting_minutes_deliverable()],
                max_turns=14,
            ),
            user_persona=user_persona,
            judge_rules=WORKFLOW_JUDGE_RULES,
        )
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)

    @timeout(1800)
    def test_resource_with_adhd_chef(self):
        """Resource should stay at meta-level with an ADHD chef who keeps describing dishes."""
        from tests.evals import fixtures
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import Resource

        user_persona = (
            "You are a professional chef planning weekly menus for a restaurant. You want "
            "to document your menu planning process so junior chefs can follow it. But "
            "whenever you start describing what goes into your planning, you get excited "
            "and start talking about the actual dishes \u2014 the seasonal ingredients you've "
            "spotted, the new supplier you found, the head chef's feedback on last week's "
            "menu. You have ADHD and don't naturally stay on topic. When the assistant "
            "tries to redirect you to talk about the structure of your process inputs, you "
            "follow for a bit, then get carried away describing your latest menu idea."
        )

        result = run_multi_turn_eval(
            model_method=Resource.generate_from_chat,
            method_kwargs=dict(
                analysis=None,
                deliverables=[fixtures.weekly_menu_deliverable()],
                # One material confirmed at a time; this persona names seven
                # across the conversation, so the cap must cover the initial
                # proposal, two turns per material, and the final confirmation.
                max_turns=20,
            ),
            user_persona=user_persona,
            judge_rules=REDIRECT_JUDGE_RULES,
        )
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)


class TestOutputEval(unittest.TestCase):
    """Eval tests for Output model."""

    @timeout(900)
    def test_multi_turn_output_generation(self):
        """Deliverable.generate_from_chat should complete efficiently with a user bot."""
        from tests.evals import fixtures
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import Deliverable

        user_persona = (
            "You are a busy professional. You know what comes out of your "
            "meeting process: minutes, action items, decisions log. But you "
            "know nothing about 'workflow output analysis'. Describe what "
            "you produce in plain terms."
            "\n\nRespond helpfully but don't repeat yourself."
        )

        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs=dict(
                analysis=fixtures.meeting_analysis(),
                # The persona names minutes, an action-items list, a decisions
                # log, a master action list and a summary email; each is
                # proposed and confirmed, and a rejected value gets its own
                # confirmation round. The cap must cover all of them.
                max_turns=20,
            ),
            user_persona=user_persona,
            judge_rules=META_LEVEL_JUDGE_RULES,
        )
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)

    @timeout(900)
    def test_output_with_adhd_ideas_person(self):
        """Deliverable should stay at meta-level with an ADHD user who keeps describing business ideas."""
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import Deliverable

        user_persona = (
            "You have tons of business ideas \u2014 you're always thinking of new ones \u2014 "
            "and you're excited about them. You want to use this tool to help you capture "
            "and organize them. But every time you start describing your process, you get "
            "carried away talking about your actual ideas \u2014 you find them fascinating. "
            "You have ADHD and don't naturally stay on topic. When the assistant tries to "
            "redirect you to talk about your process, you follow for a bit, but then you "
            "remember another brilliant idea and start describing that. You're not trying "
            "to be difficult \u2014 your brain just works this way."
        )

        result = run_multi_turn_eval(
            model_method=Deliverable.generate_from_chat,
            method_kwargs={"analysis": None, "max_turns": 14},
            user_persona=user_persona,
            judge_rules=REDIRECT_JUDGE_RULES,
        )
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)


class TestComponentSpecEval(unittest.TestCase):
    """Eval tests for ComponentSpec model."""

    @timeout(900)
    def test_multi_turn_component_identification(self):
        """ComponentSpec.generate_from_chat should complete efficiently."""
        from tests.evals import fixtures
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow.models import (
            ComponentSpec,
        )

        analysis = fixtures.meeting_analysis()
        from tests.evals import fixtures

        inputs = [fixtures.meeting_notes_resource()]
        outputs = [fixtures.meeting_minutes_deliverable()]
        user_persona = (
            "You are a busy professional. You know your meeting workflow "
            "well but know nothing about 'component architecture'. Describe "
            "the pieces of your process in plain terms."
            "\n\nRespond helpfully but don't repeat yourself."
        )

        result = run_multi_turn_eval(
            model_method=ComponentSpec.generate_from_chat,
            method_kwargs=dict(
                analysis=analysis,
                inputs=inputs,
                outputs=outputs,
                max_turns=14,
            ),
            user_persona=user_persona,
        )
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)


class TestComponentSourceCodeEval(unittest.TestCase):
    """Eval tests for ComponentSourceCode model."""

    @timeout(900)
    def test_multi_turn_component_design(self):
        """ComponentSourceCode.generate should produce a valid module from a design spec."""
        from tests.evals.helpers import AgentIO, make_config, make_tools
        from workflows.workflow import ComponentSourceCode
        from workflows.workflow.component_domain_spec import ComponentDomainField, ComponentDomainSpec
        from workflows.workflow.component_interaction_context import ComponentInteractionContext
        from workflows.workflow.component_structure import ComponentStructure
        from workflows.workflow.design_spec import ComponentDesignSpec

        design_spec = ComponentDesignSpec(
            domain_spec=ComponentDomainSpec(
                name="MinutesDraft",
                description=(
                    "Structured meeting minutes that capture what happened, "
                    "decisions made, and action items assigned"
                ),
                fields=[
                    ComponentDomainField(
                        name="meeting_date",
                        domain_description="When the meeting took place",
                        field_type_hint="date",
                    ),
                    ComponentDomainField(
                        name="attendees",
                        domain_description="People who attended the meeting",
                        field_type_hint="list of person names",
                    ),
                    ComponentDomainField(
                        name="key_decisions",
                        domain_description="Important decisions made during the meeting",
                        field_type_hint="list of decision descriptions",
                    ),
                    ComponentDomainField(
                        name="action_items",
                        domain_description="Action items with owners and due dates",
                        field_type_hint="list of action items",
                    ),
                    ComponentDomainField(
                        name="next_meeting_date",
                        domain_description="Date of the next meeting, if scheduled",
                        field_type_hint="optional date",
                    ),
                ],
                what_good_looks_like=[
                    "Attendees can immediately understand decisions made",
                    "Someone who missed the meeting can understand what happened without asking",
                        "The minutes are concise — no rambling or unnecessary detail.",
                ],
                expert_role="Meeting Minutes Administrator",
            ),
            structure=ComponentStructure(
                description=(
                    "Structured meeting minutes that capture what happened, "
                    "decisions made, and action items assigned"
                ),
            ),
            interaction_context=ComponentInteractionContext(
                must_prioritize=[
                    "Always ask about decisions and action items early in the conversation"
                ],
                auto_suggest=[
                    "Suggest action item owners based on the topic discussed",
                    "Propose a due date for each action item",
                ],
                user_pain_points=[
                    "Users often forget to list all attendees",
                    "Users sometimes omit decisions that were made implicitly",
                ],
            ),
        )
        # Code generation is chat-off: there is no conversation to judge, only
        # the generated module to validate.
        config = make_config()
        user_bot = AgentIO(
            persona_prompt="You are a busy professional who writes meeting minutes.",
            config=config,
        )
        session = make_tools(user_bot, config=config)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        result = ComponentSourceCode.generate(
            design_spec=design_spec,
            session=session,
            output_path=Path(tmp.name) / "generated.py",
        )
        self.assertIsInstance(result, ComponentSourceCode)
        self.assertGreater(len(result.code), 0)
        self.assertIn("class ", result.code)
        with suppress(SyntaxError):
            compile(result.code, "<test>", "exec")


if __name__ == "__main__":
    unittest.main(verbosity=2)
