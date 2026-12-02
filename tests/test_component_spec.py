"""Tests for ComponentSpec model."""

import unittest

from pydantic import ValidationError

from workflows.workflow.component_spec import (
    ComponentSpec,
)


class TestComponentSpec(unittest.TestCase):
    """Construction and field validation tests."""

    def make_valid(self, **overrides) -> ComponentSpec:
        kwargs = dict(
            name="Invoice",
            purpose="Generate and manage invoices for completed orders",
            scope_description=(
                "Represents the invoice lifecycle: creation, delivery, "
                "payment tracking. Does NOT represent order fulfillment "
                "or inventory management."
            ),
            required_inputs=["Order", "Customer"],
            document="a report",
            owner_role="Owner",
        )
        kwargs.update(overrides)
        return ComponentSpec.model_validate(kwargs)

    # --- Construction ---

    def test_valid_construction(self):
        c = self.make_valid()
        self.assertEqual(c.name, "Invoice")
        self.assertEqual(c.purpose, "Generate and manage invoices for completed orders")
        self.assertIn("invoice lifecycle", c.scope_description)
        self.assertEqual(c.required_inputs, ["Order", "Customer"])
        self.assertEqual(c.document, "a report")
        self.assertEqual(c.metric, "")
        self.assertEqual(c.incidental_notes, "")

    def test_incidental_notes_defaults_to_empty_string(self):
        c = self.make_valid()
        self.assertEqual(c.incidental_notes, "")

    def test_incidental_notes_can_be_set(self):
        c = self.make_valid(incidental_notes="User mentioned they use QuickBooks")
        self.assertEqual(c.incidental_notes, "User mentioned they use QuickBooks")

    def test_required_inputs_can_be_empty(self):
        c = self.make_valid(required_inputs=[])
        self.assertEqual(c.required_inputs, [])

    def test_required_inputs_with_multiple_values(self):
        c = self.make_valid(required_inputs=["Order", "Customer", "PaymentGateway"])
        self.assertEqual(len(c.required_inputs), 3)

    # --- Missing required fields ---

    def test_missing_name_raises(self):
        with self.assertRaises(ValidationError):
            self.make_valid(name="")

    def test_missing_purpose_raises(self):
        with self.assertRaises(ValidationError):
            self.make_valid(purpose="")

    def test_missing_scope_description_raises(self):
        with self.assertRaises(ValidationError):
            self.make_valid(scope_description="")

    def test_missing_document_and_metric_raises(self):
        with self.assertRaises(ValidationError):
            self.make_valid(document="", metric="")

    # --- document / metric validation ---

    def test_a_metric_component_is_valid(self):
        c = self.make_valid(document="", metric="customer churn rate")

        self.assertEqual(c.document, "")
        self.assertEqual(c.metric, "customer churn rate")

    def test_document_and_metric_together_raise(self):
        with self.assertRaises(ValidationError):
            self.make_valid(document="a report", metric="customer churn rate")

    def test_exactly_one_output_message(self):
        with self.assertRaises(ValidationError) as ctx:
            self.make_valid(document="", metric="")
        err = str(ctx.exception)
        self.assertIn("exactly one", err)
        self.assertIn("document", err)
        self.assertIn("metric", err)

    # --- Edge cases ---

    def test_long_scope_description(self):
        long_desc = "Represents X. " * 100
        c = self.make_valid(scope_description=long_desc.strip())
        self.assertTrue(c.scope_description.startswith("Represents X."))

    def test_incidental_notes_with_empty_string(self):
        c = self.make_valid(incidental_notes="")
        self.assertEqual(c.incidental_notes, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
