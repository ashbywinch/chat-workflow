"""Rendering a typed result for the person reading the conversation.

Every result record renders itself; the framework owns the surface, the
plain-text format, and the guardrail that stops schema vocabulary, Python
types, or markup from reaching a user.
"""

import json
import unittest
from typing import Annotated, override

from pydantic import BaseModel, Field, TypeAdapter

from chat_workflow.models import AgentResponse
from chat_workflow.rendering import (
    RenderContext,
    RenderError,
    RenderSurface,
    plain_type,
    render_result,
    validate_rendering,
)
from workflows.workflow.component_domain_spec import (
    ComponentDomainField,
    ComponentDomainSpec,
)
from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.component_structure import (
    ComponentStructure,
    StructField,
    ValidationRule,
)
from workflows.workflow.models.deliverable import Deliverable
from workflows.workflow.models.process_definition import (
    ProcessDefinition,
)
from workflows.workflow.models.resource import Resource


def _deliverable() -> Deliverable:
    return Deliverable(
        name="Meeting Minutes",
        description="The written record of a meeting.",
        consumer="Meeting attendees",
        format="A shared document",
        success_criteria="Every decision has an owner.",
        integration_points="Attendees receive it by email.",
        storage_requirements="Shared drive",
    )


def _component() -> ComponentSpec:
    return ComponentSpec(
        name="Meeting Minutes",
        purpose="Write up what the meeting decided.",
        scope_description="Does not cover the agenda.",
        owner_role="You",
        required_inputs=["Raw notes"],
        document="a report",
        incidental_notes="",
    )


def _domain() -> ComponentDomainSpec:
    return ComponentDomainSpec(
        name="MeetingMinutes",
        description="The record of a meeting.",
        fields=[
            ComponentDomainField(
                name="meeting_date",
                domain_description="When it happened",
                field_type_hint="date",
            )
        ],
        what_good_looks_like=["A non-attendee can catch up"],
        expert_role="Note Taker",
    )


class _NoRuleJudge(unittest.TestCase):
    """Construct real records without the LLM judge, using the documented skip flag."""

    _MODELS = (
        Deliverable,
        ProcessDefinition,
        Resource,
        ComponentSpec,
        ComponentDomainSpec,
    )

    @classmethod
    @override
    def setUpClass(cls):
        super().setUpClass()
        cls._saved_skip = {model: model._skip_llm_validation for model in cls._MODELS}
        for model in cls._MODELS:
            model._skip_llm_validation = True

    @classmethod
    @override
    def tearDownClass(cls):
        for model, value in cls._saved_skip.items():
            model._skip_llm_validation = value
        super().tearDownClass()


class TestRecordsRenderThemselves(_NoRuleJudge):
    def test_a_process(self):
        text = render_result(
            ProcessDefinition(
                steps=["Scribble notes", "Type them up"],
                orchestrating_component="You",
                participants=["You"],
            ),
            RenderContext(),
        )

        self.assertIn("the steps: Scribble notes; Type them up", text)
        self.assertIn("who is in charge: You", text)
        self.assertIn("everyone involved: You", text)
        self.assertNotIn("only person involved", text)

    def test_a_resource(self):
        text = render_result(
            Resource(
                source="Raw notes",
                format="Bullet points",
                dependencies=["The agenda"],
                validation_criteria="Every decision is captured.",
            ),
            RenderContext(),
        )

        self.assertIn("where it comes from: Raw notes", text)
        self.assertIn("what it is: Bullet points", text)
        self.assertIn("what it needs first: The agenda", text)
        self.assertIn("how you know you have everything: Every decision is captured.", text)

    def test_a_deliverable(self):
        text = render_result(_deliverable(), RenderContext())

        self.assertIn("what you call it: Meeting Minutes", text)
        self.assertIn("what it is: The written record", text)
        self.assertIn("who it is for: Meeting attendees", text)
        self.assertIn("what it looks like: A shared document", text)
        self.assertIn("how you know it is good: Every decision has an owner.", text)
        self.assertIn("who gets it next: Attendees receive it by email.", text)
        self.assertIn("where it is kept: Shared drive", text)

    def test_a_full_stop_is_not_doubled(self):
        deliverable = _deliverable().model_copy(
            update={"format": "A shared document.", "success_criteria": "Every decision has an owner."}
        )

        text = render_result(deliverable, RenderContext())

        self.assertIn("A shared document.\n", text)
        self.assertNotIn("..", text)

    def test_a_component(self):
        text = render_result(_component(), RenderContext())

        self.assertIn("what you call it: Meeting Minutes", text)
        self.assertIn("what it is for: Write up", text)
        self.assertIn("what it covers and doesn't cover: Does not cover the agenda", text)
        self.assertIn("what kind of document it makes: a report", text)
        self.assertIn("who it belongs to: You", text)
        self.assertIn("what it needs to start: Raw notes", text)
        self.assertNotIn("the metric it is responsible for", text)
        self.assertNotIn("component owns", text)

    def test_a_metric_component_shows_only_its_metric(self):
        component = _component().model_copy(
            update={"document": "", "metric": "customer churn rate"}
        )

        text = render_result(component, RenderContext())

        self.assertIn("the metric it is responsible for: customer churn rate", text)
        self.assertNotIn("what kind of document it makes", text)

    def test_a_domain_spec(self):
        text = render_result(_domain(), RenderContext())

        self.assertIn("what you call it: MeetingMinutes", text)
        self.assertIn("what it is: The record of a meeting.", text)
        self.assertIn("what it contains: meeting_date — When it happened (date)", text)
        self.assertIn("what makes it good: A non-attendee can catch up", text)
        self.assertIn("the expertise I should bring: Note Taker", text)

    def test_a_structure_uses_the_domain_hints(self):
        text = render_result(
            ComponentStructure(
                description="The artifact",
                fields=[
                    StructField(
                        name="meeting_date",
                        type_expr="str",
                        field_type_hint="date",
                        field_description="When it happened",
                    ),
                    StructField(
                        name="attendees",
                        type_expr="list[str]",
                        field_type_hint="list of person names",
                    ),
                ],
                model_validators=[
                    ValidationRule(
                        rule="Every action item has an owner.",
                        domain_origin="A missed owner is a missed task.",
                    ),
                ],
            ),
            RenderContext(),
        )

        self.assertIn("what it is: The artifact", text)
        self.assertIn("the fields:", text)
        self.assertIn("meeting date: When it happened (date)", text)
        self.assertIn("attendees: list of person names", text)
        self.assertIn("the rules: Every action item has an owner.", text)

    def test_a_list_and_an_empty_list(self):
        text = render_result(
            [
                Resource(
                    source="Raw notes",
                    format="Bullet points",
                    dependencies=[],
                    validation_criteria="Every decision is captured.",
                ),
                Resource(
                    source="The agenda",
                    format="A document",
                    dependencies=[],
                    validation_criteria="Every item is covered.",
                ),
            ],
            RenderContext(),
        )

        self.assertIn("Raw notes", text)
        self.assertIn("The agenda", text)
        self.assertEqual(render_result([], RenderContext()), "")
        self.assertEqual(render_result(None, RenderContext()), "")

    def test_a_question_label_takes_its_answer_not_a_colon(self):
        """A field phrased as a question reads "question answer", not "?:"."""
        from workflows.workflow.component_interaction_context import (
            ComponentInteractionContext,
        )

        text = render_result(
            ComponentInteractionContext(
                must_prioritize=["Decisions and their context"],
                auto_suggest=[],
                tone_preference=None,
                user_pain_points=[],
            ),
            RenderContext(),
        )

        self.assertIn("design this assistant? Decisions", text)
        self.assertNotIn("assistant?:", text)

    def test_gap_records_render_sentences_not_reprs(self):
        """A nested gap is a record the user reads, not a dataclass repr."""
        from workflows.workflow.models.gap_analysis import (
            GapAnalysis,
            IntegrationGap,
            OwnershipGap,
        )

        text = render_result(
            GapAnalysis(
                missing_components=["A weekly meal structure"],
                integration_gaps=[
                    IntegrationGap(
                        between="Shopping and cooking",
                        description="No system for low-prep ingredients",
                    )
                ],
                organizational_gaps=[
                    OwnershipGap(
                        activity="Planning around arthritis",
                        reason="Not connected to ingredient choices",
                    )
                ],
            ),
            RenderContext(),
        )

        self.assertIn("Between Shopping and cooking", text)
        self.assertIn("no one is in charge", text)
        self.assertNotIn("IntegrationGap(", text)
        self.assertNotIn("OwnershipGap(", text)
        self.assertIn("what is missing", text)


class TestTheGuardrail(unittest.TestCase):
    def _rejects(self, text: str, message: str, **context) -> None:
        with self.assertRaises(RenderError) as ctx:
            validate_rendering(text, RenderContext(**context))
        self.assertIn(message, str(ctx.exception))

    def test_the_users_own_words_are_never_censored(self):
        # A user's domain may legitimately use a word that is also a field
        # name; the guard checks display, not vocabulary.
        text = validate_rendering(
            "The consumer of this report is the finance team.",
            RenderContext(),
        )

        self.assertIn("consumer", text)

    def test_control_characters_and_markup_are_rejected(self):
        self._rejects("hello\x1b[31m", "control")
        self._rejects("<b>hello</b>", "HTML")

    def test_the_users_punctuation_is_not_censored(self):
        # A user's words may contain emphasis, a hash, or a pipe. The chat
        # shows them literally; they do not break it.
        text = validate_rendering("**urgent** | decision #2", RenderContext())

        self.assertIn("**urgent**", text)
        self.assertIn("|", text)

    def test_a_long_line_is_wrapped(self):
        text = validate_rendering(
            "Ready when " + " ".join(["specific"] * 30),
            RenderContext(max_line=60),
        )

        self.assertTrue(all(len(line) <= 60 for line in text.splitlines()))
        self.assertIn("\n", text)

    def test_an_unbreakable_word_is_rejected(self):
        self._rejects("x" * 30, "single word", max_line=20)

    def test_the_chat_is_the_default_surface(self):
        self.assertIs(RenderContext().surface, RenderSurface.CHAT)

    def test_plain_types_are_business_words(self):
        self.assertEqual(plain_type("str"), "text")
        self.assertEqual(plain_type("list[str | None]"), "a list of text")
        self.assertEqual(plain_type("list[ActionItem]"), "a list of action item")
        self.assertEqual(plain_type("dict[str, int]"), "a set of values")


class TestTheEmptyListDecision(unittest.TestCase):
    """The component decides; the framework only carries the schema."""

    class Item(BaseModel):
        name: str = Field(min_length=1)

    def test_a_plain_list_allows_empty(self):
        schema = json.dumps(TypeAdapter(AgentResponse[list[self.Item]]).json_schema())
        self.assertNotIn('"minItems"', schema)

    def test_an_annotated_list_requires_one(self):
        schema = json.dumps(
            TypeAdapter(
                AgentResponse[
                    Annotated[list[self.Item], Field(min_length=1)]
                ]
            ).json_schema()
        )
        self.assertIn('"minItems": 1', schema)

    def test_a_step_without_the_annotation_still_resolves(self):
        from chat_workflow.decorators import _inner_model

        self.assertIs(_inner_model(Annotated[list[Deliverable], Field(min_length=1)]), Deliverable)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TestRulesAreProse(unittest.TestCase):
    def test_a_rule_with_a_type_expression_is_rejected(self):
        """A type expression is not a rule; the model must say the words."""
        with self.assertRaises(ValueError):
            ValidationRule(
                rule="each action item has a description (str) and an owner (str).",
                domain_origin="Every action item has an owner.",
            )

    def test_a_rule_in_the_user_words_is_accepted(self):
        validator = ValidationRule(
            rule="every action item has an owner and a due date.",
            domain_origin="Every action item has an owner.",
        )

        self.assertIn("due date", validator.rule)

