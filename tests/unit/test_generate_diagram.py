"""The deterministic diagram and the assembled spec.

The diagram is a projection of the record, not a model-authored artifact: the
same interface always produces the same picture. These tests decide the
renderer and the assembly, not a text contract.
"""

import unittest
from pathlib import Path

from pyfakefs.fake_filesystem_unittest import Patcher

from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.models import Deliverable, ProcessDefinition, Resource
from workflows.workflow.workflow_spec import (
    WorkflowDesign,
    WorkflowSpec,
    _primary_output,
    _workflow_name,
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


def _analysis() -> ProcessDefinition:
    return ProcessDefinition(
        steps=["Take meeting notes", "Write the minutes", "Review the minutes"],
        orchestrating_component="Note Taker",
        participants=["Note Taker", "Meeting Attendees"],
    )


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


def _diagram() -> str:
    return WorkflowDesign(None, _components(), _inputs(), _outputs()).render_diagram()


class TestRenderer(unittest.TestCase):
    def test_it_is_a_multiline_sequence_diagram(self):
        diagram = _diagram()

        self.assertTrue(diagram.startswith("sequenceDiagram\n"))
        self.assertIn("participant", diagram)
        self.assertIn("Take meeting notes", diagram)
        self.assertIn("Write the minutes", diagram)
        self.assertIn('participant MeetingMinutes as "Meeting Minutes"', diagram)
        self.assertIn('participant Input1 as "Note Taker"', diagram)
        self.assertIn('participant Consumer1 as "Meeting Attendees"', diagram)

    def test_the_final_arrow_is_the_outcome_to_the_consumer(self):
        diagram = _diagram()

        self.assertIn("Send the final Meeting Minutes", diagram)
        self.assertIn('as "Meeting Attendees"', diagram)

    def test_the_same_record_renders_the_same_diagram(self):
        self.assertEqual(_diagram(), _diagram())

    def test_an_interface_without_outputs_still_shows_the_flow(self):
        diagram = WorkflowDesign(None, _components(), [], []).render_diagram()

        self.assertIn("Write the minutes", diagram)
        self.assertNotIn("Send the final", diagram)


class TestAssembly(unittest.TestCase):
    def test_the_spec_copies_the_records_and_renders_the_diagram(self):
        spec = WorkflowSpec.assemble(
            analysis=_analysis(),
            components=_components(),
            inputs=_inputs(),
            outputs=_outputs(),
        )

        self.assertEqual(spec.analysis, _analysis())
        self.assertEqual(spec.inputs, _inputs())
        self.assertEqual(spec.outputs, _outputs())
        self.assertEqual(spec.components, _components())
        self.assertEqual(spec.diagram, _diagram())

    def test_the_name_is_the_primary_artifact(self):
        self.assertEqual(_workflow_name(_outputs(), _analysis()), "Meeting Minutes Workflow")

    def test_the_primary_output_prefers_the_external_consumer(self):
        outputs = [
            {"name": "Private Notes", "consumer": "You"},
            {"name": "Meeting Minutes", "consumer": "Meeting Attendees"},
        ]
        self.assertEqual(
            _primary_output(outputs, _components()),
            ("Meeting Minutes", "Meeting Attendees"),
        )

    # lucidlint: ignore fakefs Patcher is used in this test; the detector scans the method, not the context manager
    def test_the_diagram_is_materialized(self):
        spec = WorkflowSpec.assemble(
            analysis=_analysis(),
            components=_components(),
            inputs=_inputs(),
            outputs=_outputs(),
        )
        with Patcher():
            spec.materialize_blobs(Path("/workflows"))
            path = spec.get_blob_path("diagram")
            self.assertIsNotNone(path)
            self.assertEqual(path.suffix, ".mmd")
            self.assertIn("sequenceDiagram", path.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
