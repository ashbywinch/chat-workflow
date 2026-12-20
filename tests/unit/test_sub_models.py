"""Tests for workflow sub-models."""

import unittest

from pydantic import ValidationError

from tests.conftest import invalid_model
from workflows.workflow import ComponentDomainField, ComponentDomainSpec, ComponentSourceCode
from workflows.workflow.models import (
    ComponentSpec,
    Deliverable,
    ProcessDefinition,
    Resource,
)


class TestComponentDomainSpec(unittest.TestCase):
    def _spec(self, **overrides):
        fields = dict(
            name="Meeting minutes",
            description="The record of a meeting",
            fields=[
                ComponentDomainField(
                    name="decision",
                    domain_description="What was decided",
                    field_type_hint="text",
                )
            ],
            what_good_looks_like=["Every decision explains why it was made"],
            expert_role="Meeting Minutes Administrator",
        )
        fields.update(overrides)
        return ComponentDomainSpec(**fields)

    def test_a_component_carries_at_least_one_judged_rule(self):
        """Without a non-deterministic rule the artifact is a schema, not a component."""
        with self.assertRaises(ValidationError):
            self._spec(what_good_looks_like=[])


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
            invalid_model(ProcessDefinition)


class TestResource(unittest.TestCase):
    def test_valid_instance(self):
        model = Resource(
            source="Customer",
            name="Customer details",
            format="A JSON file",
            deliverables=["Invoice"],
            dependencies=["Customer profile"],
        )
        self.assertEqual(model.source, "Customer")
        self.assertEqual(model.dependencies, ["Customer profile"])

    def test_default_dependencies(self):
        model = Resource(
            source="System",
            name="Account export",
            format="A CSV file",
            deliverables=["Invoice"],
        )
        self.assertEqual(model.dependencies, [])

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            invalid_model(Resource)


class TestDeliverable(unittest.TestCase):
    def test_valid_instance(self):
        model = Deliverable(
            name="Invoice",
            description="Processed invoice records",
            consumer="Billing System",
            format="XML",
            object_evaluation_criteria="All invoices processed",
            integration_points="API endpoint",
        )
        self.assertEqual(model.consumer, "Billing System")

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError):
            invalid_model(Deliverable)

    def test_consumer_must_not_be_the_artifact(self):
        with self.assertRaises(ValidationError):
            Deliverable(
                name="Customer",
                description="Customer profile",
                consumer="Customer",
                format="JSON",
                object_evaluation_criteria="Complete",
                integration_points="API",
            )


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
            invalid_model(ComponentSpec)

    def test_name_ending_in_activity_is_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            ComponentSpec(
                name="Minutes Distribution",
                purpose="Distribute the minutes",
                required_inputs=["Final Minutes"],
                scope_description=("Sends the minutes to attendees. Out of scope: editing them."),
                document="a report",
                owner_role="Owner",
            )
        self.assertIn("Minutes Distribution Record", str(ctx.exception))


class TestComponentSourceCode(unittest.TestCase):
    def test_missing_code(self):
        with self.assertRaises(ValidationError):
            invalid_model(ComponentSourceCode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
