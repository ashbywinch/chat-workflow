"""Tests for Component and ComponentSourceCode validation.

The LLM-judged rules are exercised by the eval suite. Here we test the
deterministic validators and the rule catalogue they are drawn from.
"""

import unittest
from pathlib import Path
from typing import override

from pydantic import ValidationError

from workflows.workflow import ComponentSourceCode
from workflows.workflow.component import Component


class TestComponentRuleCatalogue(unittest.TestCase):
    def test_component_collects_metadata_rules(self):
        """Component validates its own metadata (name, purpose, expert_role)."""
        rules = Component.collect_all_rules()
        self.assertTrue(len(rules) >= 2)
        self.assertTrue(any("name" in r.lower() for r in rules), "Should have a rule about the name field")

    def test_generated_component_collects_code_quality_rules(self):
        """ComponentSourceCode judges the judgment calls, not schema mechanics."""
        rules = ComponentSourceCode.collect_all_rules()
        self.assertTrue(len(rules) >= 4)
        self.assertFalse(
            any("inherits LLMValidated" in r for r in rules),
            "Inheritance is deterministic and belongs to validate_content",
        )
        self.assertTrue(
            any("deterministic check could decide" in r for r in rules),
            "Should reject a judged rule a deterministic check could decide",
        )
        self.assertFalse(
            any("description=" in r for r in rules),
            "Field descriptions are deterministic, not judged",
        )
        self.assertFalse(
            any("min_length" in r for r in rules),
            "min_length is deterministic, not judged",
        )
        self.assertTrue(
            any("atomic_workflow_step" in r or "docstring" in r for r in rules),
            "Should validate the @atomic_workflow_step method's docstring quality",
        )


class TestComponentSingleResponsibility(unittest.TestCase):
    """The deterministic 'also' guard runs even when the LLM judge is off."""

    @override
    def setUp(self) -> None:
        self._saved_skip = Component._skip_llm_validation
        Component._skip_llm_validation = True
        self.addCleanup(
            setattr, Component, "_skip_llm_validation", self._saved_skip
        )

    def _component(self, purpose: str) -> Component:
        return Component(
            name="TestComponent",
            purpose=purpose,
            code_path=Path("test.py"),
            model_class="TestModel",
            expert_role="Domain Expert",
            document="a report",
            owner_role="Owner",
        )

    def test_a_valid_component_is_accepted(self):
        component = self._component("Processes customer invoices end to end")

        self.assertEqual(component.purpose, "Processes customer invoices end to end")

    def test_a_purpose_with_also_is_rejected(self):
        with self.assertRaises(ValidationError):
            self._component(
                "Manages user authentication also handles profile management"
            )

    def test_a_purpose_with_and_is_accepted(self):
        """'and' joins one responsibility's parts; only 'also' adds another."""
        purpose = "Manages user authentication and profile settings"
        component = self._component(purpose)

        self.assertEqual(component.purpose, purpose)


if __name__ == "__main__":
    unittest.main(verbosity=2)
