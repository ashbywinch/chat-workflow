"""Tests for the prompt builder: parameters, task, checklist and rules."""

import unittest
from typing import Annotated

from pydantic import BaseModel, Field

from chat_workflow.annotations import Validation
from chat_workflow.decorators import _build_prompt, atomic_workflow
from chat_workflow.mixins import LLMValidated
from chat_workflow.prompt_builder import build_params_section


class InnerShape(BaseModel):
    """A nested input shape."""

    name: str = Field(..., description="The name of the thing", min_length=1)


def example_workflow(
    inner: Annotated[InnerShape, "The inner shape"],
):
    """Do the example task."""


class TestBuildParamsSection(unittest.TestCase):
    def test_includes_pydantic_model_shape(self):
        section = build_params_section(
            example_workflow,
            {"inner": InnerShape(name="x")},
        )

        self.assertIn("The name of the thing", section)
        self.assertIn("minLength", section)
        self.assertIn("Shape", section)

    def test_skips_shape_already_in_output_schema(self):
        section = build_params_section(
            example_workflow,
            {"inner": InnerShape(name="x")},
            skip_shapes=frozenset({"InnerShape"}),
        )

        self.assertNotIn("  Shape:", section)
        self.assertIn("The inner shape", section)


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

    def test_the_opening_combines_purpose_and_facts(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertIn("one substantive move", prompt)
        self.assertIn("what it turns the inputs into", prompt)
        self.assertIn("then state what you can already see", prompt)

    def test_chat_on_retry_states_the_two_endings(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
            chat_on_retry=True,
        )

        self.assertIn("## If the result is rejected", prompt)
        self.assertIn("intent='continue'", prompt)
        self.assertIn("do not send the same result twice", prompt)

    def test_the_retry_policy_is_absent_by_default(self):
        prompt = _build_prompt(
            example_workflow,
            {"inner": InnerShape(name="x")},
            return_type=InnerShape,
            conversation_rules={"No repetition": "Do not repeat."},
            chat=True,
        )

        self.assertNotIn("## If the result is rejected", prompt)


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
    def test_validation_rule_reaches_json_schema(self):
        class Validated(LLMValidated):
            x: Annotated[str, Validation("must be nonempty")] = Field(
                ..., description="x"
            )

        description = Validated.model_json_schema()["properties"]["x"]["description"]
        self.assertIn("must be nonempty", description)


class TestChatOnRetryOption(unittest.TestCase):
    def test_it_requires_a_chat_step(self):
        with self.assertRaises(TypeError):
            atomic_workflow(chat=False, chat_on_retry=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
