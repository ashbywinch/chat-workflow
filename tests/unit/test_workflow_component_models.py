"""Tests for Workflow and Component models."""

import unittest
from pathlib import Path

from pydantic import ValidationError
from pyfakefs.fake_filesystem_unittest import Patcher

from chat_workflow.mixins import get_blob_fields
from tests.conftest import invalid_model
from workflows.workflow.component import Component
from workflows.workflow.component_spec import ComponentSpec
from workflows.workflow.models import (
    Deliverable,
    ProcessDefinition,
    Resource,
)
from workflows.workflow.workflow_spec import WorkflowSpec


class TestWorkflowModel(unittest.TestCase):
    def make_valid_workflow(self) -> WorkflowSpec:
        return WorkflowSpec.model_construct(
            name="Order Processing Workflow",
            analysis=ProcessDefinition(
                steps=["Manage orders"],
                orchestrating_component="Order Manager",
                participants=["Order Manager", "Inventory"],
            ),
            diagram=(
                "sequenceDiagram\n"
                'participant Order as "Order"\n'
                'participant Inventory as "Inventory"\n'
                "Order->>Order: Manage orders\n"
                "Order->>Inventory: Send the final Test"
            ),
            inputs=[
                Resource(
                    source="Customer",
                    name="Customer details",
                    format="A CRM record",
                    deliverables=["Invoice"],
                )
            ],
            outputs=[
                Deliverable(
                    name="Test",
                    description="Test",
                    consumer="Inventory",
                    format="Event",
                    object_evaluation_criteria="Items reserved",
                    integration_points="Inventory API",
                )
            ],
            components=[
                ComponentSpec(
                    name="Order",
                    purpose="Manage orders",
                    scope_description="Manage orders",
                    required_inputs=["Customer details"],
                    steps=["Manage orders"],
                    document="a report",
                    owner_role="Owner",
                )
            ],
            trigger_conditions="",
        )

    def test_get_blob_fields_finds_diagram(self):
        blobs = get_blob_fields(WorkflowSpec)
        self.assertIn("diagram", blobs)
        self.assertEqual(blobs["diagram"], ".mmd")

    def test_materialize_blobs(self):
        wf = self.make_valid_workflow()
        with Patcher():
            wf.materialize_blobs(Path("/workflows"))
            path = wf.get_blob_path("diagram")
            self.assertIsNotNone(path)
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".mmd")

    def test_quality_rules_are_non_deterministic(self):
        """WorkflowSpec judges coherence and fit; coverage stays deterministic."""
        rules = WorkflowSpec.collect_all_rules()
        self.assertTrue(any("coherent end-to-end flow" in rule for rule in rules))
        self.assertTrue(any("`trigger_conditions`" in rule for rule in rules))
        self.assertFalse(any("Every step in" in rule for rule in rules))

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            invalid_model(WorkflowSpec)


class TestComponentModel(unittest.TestCase):
    def make_valid_component(self) -> Component:
        return Component.model_construct(
            name="Order",
            purpose="Manage the complete order lifecycle",
            code_path=Path("/tmp/workflows/order/order.py"),
            model_class="Order",
            expert_role="Order Management Expert",
            document="a report",
            owner_role="Owner",
        )

    def test_default_execution_complexity(self):
        c = self.make_valid_component()
        self.assertEqual(c.execution_complexity, "simple")

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            invalid_model(Component)


class TestComponentSpecName(unittest.TestCase):
    """The name is the artifact, not the activity or the process around it."""

    def make_spec(self, name: str) -> ComponentSpec:
        return ComponentSpec(
            name=name,
            purpose="Deliver one coherent outcome",
            scope_description="Does one thing and not another",
            required_inputs=[],
            document="a report",
            owner_role="Owner",
        )

    def test_concrete_artifact_names_are_accepted(self):
        for name in ("MeetingNotes", "Meeting Minutes", "Approval Record", "Invoice", "Order"):
            with self.subTest(name=name):
                self.assertEqual(self.make_spec(name).name, name)

    def test_agent_noun_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            self.make_spec("Meeting Minutes Emailer")
        self.assertIn("agent noun", str(ctx.exception))

    def test_compound_agent_noun_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            self.make_spec("DomainNounEmailer")
        self.assertIn("agent noun", str(ctx.exception))

    def test_activity_name_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            self.make_spec("Approval")
        self.assertIn("activity", str(ctx.exception))

    def test_compound_process_name_is_rejected_with_the_artifact(self):
        with self.assertRaises(ValidationError) as ctx:
            self.make_spec("MeetingNotesWorkflow")
        message = str(ctx.exception)
        self.assertIn("workflow", message)
        self.assertIn("MeetingNotes", message)

    def test_process_suffix_as_a_separate_word_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            self.make_spec("Review Process")
        self.assertIn("Review", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
