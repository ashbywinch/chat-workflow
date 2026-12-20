"""Tests for the prompt builder: parameters, task, checklist and rules."""

import unittest
from typing import Annotated

from pydantic import BaseModel, Field

from chat_workflow.annotations import Validation
from chat_workflow.decorators import _build_prompt, atomic_workflow_step
from chat_workflow.mixins import LLMValidated
from chat_workflow.stepprompt import StepPrompt


class InnerShape(BaseModel):
    """A nested input shape."""

    name: str = Field(..., description="The name of the thing", min_length=1)


class OtherShape(BaseModel):
    """An output-only shape."""

    value: str = Field(..., description="The value")


class JudgedInner(LLMValidated):
    """A nested judged model."""

    _validation_rules = ["The inner rule holds."]

    name: Annotated[str, Validation("The name rule holds.")] = Field(..., description="name")


class JudgedOuter(LLMValidated):
    """A judged model with a nested judged model."""

    _validation_rules = ["The outer rule holds."]

    inner: list[JudgedInner]


def judged_workflow() -> JudgedOuter:
    """Return the judged outer."""
    ...


def example_workflow(
    inner: Annotated[InnerShape, "The inner shape"],
):
    """Do the example task."""


def undocumented_workflow(
    inner: Annotated[InnerShape, "The inner shape"],
):
    ...


class TestBuildTypesSection(unittest.TestCase):
    def test_includes_the_input_model_schema(self):
        section = StepPrompt(example_workflow).types_section()

        self.assertIn("## Types", section)
        self.assertIn("### InnerShape", section)
        self.assertIn("The name of the thing", section)
        self.assertIn("minLength", section)

    def test_a_type_that_is_only_the_output_is_not_listed(self):
        def step(inner: InnerShape) -> OtherShape: ...

        section = StepPrompt(step).types_section()

        self.assertIn("### InnerShape", section)
        self.assertNotIn("### OtherShape", section)


class TestBuildInputsSection(unittest.TestCase):
    def test_shows_type_presence_and_value(self):
        section = StepPrompt(example_workflow, runtime_kwargs={"inner": InnerShape(name="x")}).inputs_section()

        self.assertIn("## Inputs", section)
        self.assertIn("- inner: InnerShape — provided", section)
        self.assertIn('"name": "x"', section)
        self.assertIn("The inner shape", section)

    def test_an_absent_optional_input_says_not_provided(self):
        def step(inner: InnerShape | None = None): ...

        section = StepPrompt(step).inputs_section()

        self.assertIn("- inner: InnerShape | null — not provided", section)
        self.assertIn("Do not ask the user for it", section)


class TestBuildPrompt(unittest.TestCase):
    def test_includes_procedure_checklist_and_object_rules(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn("Do the example task.", prompt)
        self.assertIn("## Conversation checklist", prompt)
        self.assertIn("No repetition", prompt)
        self.assertNotIn("## Task", prompt)

    def test_includes_the_step_inputs(self):
        """A child's output reaches the parent as a parameter, not as turns."""
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="the child's output")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn("the child's output", prompt)

    def test_chat_off_omits_conversation_checklist(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=False,
        )

        self.assertIn("Do the example task.", prompt)
        self.assertNotIn("## Conversation checklist", prompt)
        self.assertNotIn("## Task", prompt)

    def test_a_docstring_replaces_the_default_step_prompt(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn("Do the example task.", prompt)
        self.assertNotIn("broadly suggest the output", prompt)

    def test_the_default_step_prompt_covers_propose_and_explore(self):
        prompt = _build_prompt(
            undocumented_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn("broadly suggest the output", prompt)
        self.assertIn("active listening", prompt)
        self.assertIn("warm, friendly", prompt)
        self.assertIn("Ask at most one thing per turn", prompt)

    def test_the_default_step_prompt_handles_an_answer_that_breaks_a_rule(self):
        prompt = _build_prompt(
            undocumented_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn(
            "If the user's answer would break a rule, explain clearly how it "
            "would break the rule and discuss with the user what alternative "
            "option would be appropriate.",
            prompt,
        )

    def test_the_default_prompt_gives_a_user_correction_precedence_over_inputs(self):
        prompt = _build_prompt(
            undocumented_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn(
            "If the user corrects one of them, accept the correction and use "
            "the user's value in the result; do not insist on the input.",
            prompt,
        )

    def test_the_default_prompt_returns_success_without_reasking_confirmed_facts(self):
        prompt = _build_prompt(
            undocumented_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn(
            "Never ask the user to confirm a fact they have already given or "
            "confirmed. Once every value is established or follows from what they "
            "said, return success.",
            prompt,
        )

    def test_a_step_without_a_user_gets_the_no_user_text(self):
        prompt = _build_prompt(
            undocumented_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=False,
        )

        self.assertIn("No user is available. Produce the result", prompt)
        self.assertNotIn("broadly suggest the output", prompt)

    def test_a_chat_off_step_keeps_the_docstring_and_the_no_user_text(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=False,
        )

        self.assertIn("Do the example task.", prompt)
        self.assertIn("No user is available. Produce the result", prompt)
        self.assertNotIn("broadly suggest the output", prompt)

    def test_a_step_with_a_user_gets_the_finish_text(self):
        prompt = _build_prompt(
            undocumented_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn(
            "Only when the user has provided or explicitly approved enough "
            "information to generate an object that will pass ALL checks, return success",
            prompt,
        )

    def test_a_rejected_result_has_no_standing_policy(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertNotIn("## If the result is rejected", prompt)
        self.assertNotIn("Never invent a value", prompt)


class TestNoProtocolText(unittest.TestCase):
    """The schema owns the protocol; an authored prompt never restates it."""

    def test_prompt_does_not_state_the_response_protocol(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        lowered = prompt.lower()
        for phrase in (
            "return json",
            "put the user-facing text in `message`",
            "never reply with plain text",
            "set `intent`",
        ):
            self.assertNotIn(phrase, lowered)


class TestValidationSchema(unittest.TestCase):
    def test_nested_model_rules_reach_the_prompt(self):
        prompt = _build_prompt(
            judged_workflow,
            {},
            return_type=JudgedOuter,
            conversation_rules={},
            chat=True,
        )

        self.assertIn("The outer rule holds.", prompt)
        self.assertIn("[inner] The inner rule holds.", prompt)
        # The field rule is already in the schema Pydantic serialises.
        self.assertNotIn("The name rule holds.", prompt)
        schema = JudgedOuter.model_json_schema()
        self.assertIn(
            "The name rule holds.",
            schema["$defs"]["JudgedInner"]["properties"]["name"]["description"],
        )

    def test_validation_rule_reaches_json_schema(self):
        class Validated(LLMValidated):
            x: Annotated[str, Validation("must be nonempty")] = Field(..., description="x")

        description = Validated.model_json_schema()["properties"]["x"]["description"]
        self.assertIn("must be nonempty", description)


class TestChatOnRetryOption(unittest.TestCase):
    def test_it_requires_a_chat_step(self):
        with self.assertRaises(TypeError):
            atomic_workflow_step(chat=False, chat_on_retry=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
