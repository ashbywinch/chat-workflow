"""The workflow's design rules: coverage, gaps and assembly.

The diagram is no longer a rule; the record is. These tests decide whether the
components cover the process, the inputs reach a component, and the outputs are
produced.
"""

import unittest

from pydantic import ValidationError

from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.models import Deliverable, ProcessDefinition, Resource
from workflows.workflow.workflow_spec import (
    WorkflowDesign,
    WorkflowSpec,
    _input_matches,
    _same_step,
)


def _analysis(steps: list[str] | None = None) -> ProcessDefinition:
    return ProcessDefinition(
        steps=steps or ["Take meeting notes", "Write the minutes", "Review the minutes"],
        orchestrating_component="Note Taker",
        participants=["Note Taker", "Meeting Attendees"],
    )


def _components() -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="Meeting Notes",
            purpose="Capture the raw notes.",
            scope_description="Not the minutes.",
            required_inputs=["Raw notes"],
            steps=["Take meeting notes"],
            document="raw meeting notes",
            owner_role="Note Taker",
        ),
        ComponentSpec(
            name="Meeting Minutes",
            purpose="Write the minutes.",
            scope_description="Not the agenda.",
            required_inputs=["Raw notes"],
            steps=["Write the minutes", "Review the minutes"],
            document="meeting minutes",
            owner_role="Note Taker",
        ),
    ]


def _inputs() -> list[Resource]:
    return [
        Resource(
            source="Note Taker",
            name="Raw notes",
            format="Handwritten notes",
            deliverables=["Meeting Minutes"],
        )
    ]


def _outputs() -> list[Deliverable]:
    return [
        Deliverable(
            name="Meeting Minutes",
            description="The record of the meeting.",
            consumer="Meeting Attendees",
            format="A document",
            object_evaluation_criteria="Every decision has an owner.",
            integration_points="They receive it by email.",
        )
    ]


class TestSteps(unittest.TestCase):
    def test_the_same_step_may_be_phrased_differently(self):
        self.assertTrue(_same_step("Take meeting notes", "take the meeting notes"))

    def test_a_different_step_is_not_the_same(self):
        self.assertFalse(_same_step("Take meeting notes", "Write the minutes"))

    def test_an_input_must_be_copied_from_the_material(self):
        resource = Resource(
            source="Note Taker",
            name="Free-text notes",
            format="Handwritten notes",
            deliverables=["Meeting Minutes"],
        )
        self.assertTrue(_input_matches("Free-text notes", resource))
        self.assertFalse(_input_matches("Note Taker", resource))
        self.assertFalse(_input_matches("Raw meeting notes", resource))

    def test_an_unrelated_input_does_not_match(self):
        self.assertFalse(
            _input_matches(
                "Calendar invite",
                Resource(
                    source="Note Taker",
                    name="Free-text notes",
                    format="Handwritten notes",
                    deliverables=["Meeting Minutes"],
                ),
            )
        )


class TestCoverage(unittest.TestCase):
    def test_a_complete_design_has_no_gaps(self):
        self.assertEqual(
            WorkflowDesign(_analysis(), _components(), _inputs(), _outputs()).coverage_errors(),
            [],
        )

    def test_a_step_with_no_component_is_named(self):
        analysis = _analysis(["Take meeting notes", "Write the minutes", "Review the minutes", "Send the minutes"])
        errors = WorkflowDesign(analysis, _components(), _inputs(), _outputs()).coverage_errors()
        self.assertTrue(any("Send the minutes" in error for error in errors))

    def test_a_step_claimed_twice_is_named(self):
        components = _components()
        components[0].steps.append("Write the minutes")
        errors = WorkflowDesign(_analysis(), components, _inputs(), _outputs()).coverage_errors()
        self.assertTrue(any("more than one component" in error for error in errors))

    def test_an_invented_step_is_named(self):
        components = _components()
        components[1].steps.append("Buy a new laptop")
        errors = WorkflowDesign(_analysis(), components, _inputs(), _outputs()).coverage_errors()
        self.assertTrue(any("Buy a new laptop" in error for error in errors))

    def test_a_component_with_no_step_is_named(self):
        components = _components()
        components[0].steps = []
        errors = WorkflowDesign(_analysis(), components, _inputs(), _outputs()).coverage_errors()
        self.assertTrue(any("performs no step" in error for error in errors))

    def test_an_unconsumed_input_is_named(self):
        inputs = [
            *_inputs(),
            Resource(
                source="You",
                name="Calendar invite",
                format="A calendar entry",
                deliverables=["Meeting Minutes"],
            ),
        ]
        errors = WorkflowDesign(_analysis(), _components(), inputs, _outputs()).coverage_errors()
        self.assertTrue(any("Calendar invite" in error for error in errors))

    def test_an_invented_required_input_is_named(self):
        components = _components()
        components[0].required_inputs = ["Raw notes", "Note Taker"]
        errors = WorkflowDesign(
            _analysis(), components, _inputs(), _outputs()
        ).coverage_errors()
        self.assertTrue(
            any("Note Taker" in error and "no workflow input" in error for error in errors)
        )

    def test_an_exact_format_with_parentheses_is_accepted(self):
        """The deterministic check compares the material, not its prose shape."""
        material = "the meeting invite (with title, date, and attendee list)"
        inputs = [
            Resource(
                source="Organizer",
                name=material,
                format="A meeting invite",
                deliverables=["Meeting Minutes"],
            )
        ]
        components = _components()
        for component in components:
            component.required_inputs = [material]
        errors = WorkflowDesign(
            _analysis(), components, inputs, _outputs()
        ).coverage_errors()
        self.assertFalse(any("meeting invite" in error for error in errors))

    def test_an_unproduced_output_is_named(self):
        outputs = [*_outputs(), _outputs()[0].model_copy(update={"name": "Action List"})]
        errors = WorkflowDesign(_analysis(), _components(), _inputs(), outputs).coverage_errors()
        self.assertTrue(any("Action List" in error for error in errors))


class TestWorkflowSpecRule(unittest.TestCase):
    def test_the_spec_rejects_a_design_that_does_not_cover_the_work(self):
        with self.assertRaises(ValidationError):
            WorkflowSpec.assemble(
                analysis=_analysis(
                    ["Take meeting notes", "Write the minutes", "Review the minutes", "Send the minutes"]
                ),
                components=_components(),
                inputs=_inputs(),
                outputs=_outputs(),
            )

    def test_the_spec_accepts_a_complete_design(self):
        spec = WorkflowSpec.assemble(
            analysis=_analysis(),
            components=_components(),
            inputs=_inputs(),
            outputs=_outputs(),
        )
        self.assertEqual(len(spec.components), 2)

    def test_the_judge_payload_omits_the_diagram(self):
        """The diagram is a projection; no rule judges its text."""
        spec = WorkflowSpec.assemble(
            analysis=_analysis(),
            components=_components(),
            inputs=_inputs(),
            outputs=_outputs(),
        )

        payload = spec._judge_payload()

        self.assertNotIn('"diagram"', payload)
        self.assertNotIn("sequenceDiagram", payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
