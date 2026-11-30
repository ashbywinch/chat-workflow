"""Tests for workflow sub-models."""

import unittest

from pydantic import ValidationError

from workflows.workflow import ComponentSourceCode
from workflows.workflow.models import (
    ComponentSpec,
    Deliverable,
    GapAnalysis,
    ProcessDefinition,
    Resource,
)
from workflows.workflow.models.gap_analysis import IntegrationGap, OwnershipGap


class TestProcessDefinition(unittest.TestCase):
    def test_valid_instance(self):
        model = ProcessDefinition(
            steps=["Receive request", "Check completeness"],
            orchestrating_component="Case Management",
            participants=["Case Worker", "Manager"],
        )
        self.assertEqual(len(model.steps), 2)
        self.assertEqual(model.orchestrating_component, "Case Management")

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            ProcessDefinition()

class TestResource(unittest.TestCase):
    def test_valid_instance(self):
        model = Resource(
            source="Customer",
            format="JSON",
            dependencies=["Customer profile"],
            validation_criteria="Must include customer ID",
        )
        self.assertEqual(model.source, "Customer")
        self.assertEqual(model.dependencies, ["Customer profile"])

    def test_default_dependencies(self):
        model = Resource(
            source="System",
            format="CSV",
            validation_criteria="File must exist",
        )
        self.assertEqual(model.dependencies, [])

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            Resource()


class TestDeliverable(unittest.TestCase):
    def test_valid_instance(self):
        model = Deliverable(
            name="Invoice",
            description="Processed invoice records",
            consumer="Billing System",
            format="XML",
            success_criteria="All invoices processed",
            integration_points="API endpoint",
            storage_requirements="Database archive",
        )
        self.assertEqual(model.consumer, "Billing System")

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            Deliverable()

    def test_consumer_must_not_be_the_artifact(self):
        with self.assertRaises(ValidationError):
            Deliverable(
                name="Customer",
                description="Customer profile",
                consumer="Customer",
                format="JSON",
                success_criteria="Complete",
                integration_points="API",
                storage_requirements="Database",
            )


class TestGapAnalysis(unittest.TestCase):
    def test_valid_instance(self):
        model = GapAnalysis(
            missing_components=["Payment Processor"],
            missing_steps=["Create Payment"],
            integration_gaps=[IntegrationGap(
                between="Billing → Payment",
                description="Handoff unclear",
            )],
            organizational_gaps=[OwnershipGap(
                activity="Reconciliation",
                reason="No owner assigned",
            )],
            recommendations=["Create Payment Processor component"],
        )
        self.assertEqual(len(model.missing_components), 1)

    def test_empty_gap_analysis_is_valid(self):
        model = GapAnalysis()
        self.assertEqual(len(model.missing_components), 0)


class TestComponentSpec(unittest.TestCase):
    def test_valid_instance(self):
        model = ComponentSpec(
            name="Invoice",
            purpose="Manage invoice lifecycle",
            required_inputs=["Order details"],
            scope_description="description", 
            document="a report",
            owner_role="Owner",
        )
        self.assertEqual(model.name, "Invoice")
        self.assertEqual(model.document, "a report")

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            ComponentSpec()

    def test_name_ending_in_activity_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            ComponentSpec(
                name="Minutes Distribution",
                purpose="Distribute the minutes",
                required_inputs=["Final Minutes"],
                scope_description=(
                    "Sends the minutes to attendees. Out of scope: editing them."
                ),
                document="a report",
                owner_role="Owner",
            )
        self.assertIn("Minutes Distribution Record", str(ctx.exception))


class TestComponentSourceCode(unittest.TestCase):
    def test_missing_code(self):
        with self.assertRaises(ValidationError):
            ComponentSourceCode()


if __name__ == "__main__":
    unittest.main(verbosity=2)
