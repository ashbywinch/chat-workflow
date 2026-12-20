"""User-facing labels keep the result schema out of the assistant's message."""

import unittest
from typing import Annotated

from chat_workflow.annotations import UserLabel, user_labels
from chat_workflow.mixins import LLMValidated


class LabelledResult(LLMValidated):
    object_evaluation_criteria: Annotated[
        str,
        UserLabel(phrase="how you know it is good", aliases=("success criteria", "criteria")),
    ]


class LabelledInput(LLMValidated):
    orchestrating_component: Annotated[
        str,
        UserLabel(phrase="who keeps things moving", aliases=("orchestrating component", "orchestrating")),
    ]
    steps: Annotated[
        list[str],
        UserLabel(phrase="the steps", aliases="steps", guard=False),
    ]


class TestUserLabelExtraction(unittest.TestCase):
    def test_label_sits_on_the_field(self):
        labels = user_labels(LabelledResult)

        self.assertEqual(labels["object_evaluation_criteria"].phrase, "how you know it is good")
        self.assertIn("criteria", labels["object_evaluation_criteria"].aliases)


class TestVocabularyPrompt(unittest.TestCase):
    def test_the_phrase_is_the_schema_user_label_of_the_result_field(self):
        """The label lives on the class and is rendered where the model writes."""
        label = LabelledResult.model_json_schema()["properties"]["object_evaluation_criteria"]["userLabel"]

        self.assertEqual(label, "how you know it is good")

    def test_the_phrase_is_the_schema_user_label_of_an_input_field(self):
        labels = LabelledInput.model_json_schema()["properties"]

        self.assertEqual(labels["orchestrating_component"]["userLabel"], "who keeps things moving")
        self.assertEqual(labels["steps"]["userLabel"], "the steps")

    def test_the_description_is_the_field_meaning_not_a_second_label(self):
        """A model reading the schema sees one label, not the phrase twice."""
        field = LabelledResult.model_json_schema()["properties"]["object_evaluation_criteria"]

        self.assertEqual(field["userLabel"], "how you know it is good")
        self.assertNotIn("User facing label", field.get("description", ""))

    def test_input_models_are_read_from_the_signature(self):
        from chat_workflow.stepprompt import StepPrompt

        def step(
            analysis: Annotated[LabelledInput, "What the person told you"],
        ) -> LabelledResult: ...

        self.assertEqual(StepPrompt(step).input_models(), (LabelledInput,))
        self.assertEqual(
            StepPrompt(step).user_parameter_labels(),
            {"analysis": "What the person told you"},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
