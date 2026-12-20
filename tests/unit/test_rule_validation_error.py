"""A judged-rule failure keeps its structured verdicts."""

from __future__ import annotations

import unittest
from typing import ClassVar, override

from pydantic import ValidationError as PydanticValidationError

from chat_workflow.exceptions import ValidationError
from chat_workflow.mixins import (
    LLMValidated,
    RuleValidationError,
    RuleVerdict,
)


class TestRuleValidationError(unittest.TestCase):
    def _failures(self) -> list[RuleVerdict]:
        return [
            RuleVerdict(
                rule="Each entry is one requirement.",
                verdict="fail",
                reasoning="Two entries combine requirements.",
                evidence="entry one; entry two",
            ),
            RuleVerdict(
                rule="Names are nouns.",
                verdict="fail",
                reasoning="The name is a verb.",
                evidence="name: GenerateInvoice",
            ),
        ]

    def test_the_structured_failures_are_retained(self):
        error = RuleValidationError(self._failures())

        self.assertEqual([failure.rule for failure in error.failures], [
            "Each entry is one requirement.",
            "Names are nouns.",
        ])
        self.assertEqual(error.failures[0].evidence, "entry one; entry two")

    def test_the_message_renders_each_failure_separately(self):
        error = RuleValidationError(self._failures())
        message = str(error)

        self.assertIn("Rule failed: Each entry is one requirement.", message)
        self.assertIn("Evidence: entry one; entry two", message)
        self.assertIn("Rule failed: Names are nouns.", message)
        self.assertIn("Reasoning: The name is a verb.", message)

    def test_empty_failures_are_a_programming_error(self):
        with self.assertRaises(ValueError):
            RuleValidationError([])

    def test_a_pass_is_not_a_failure(self):
        with self.assertRaises(ValueError):
            RuleValidationError([
                RuleVerdict(
                    rule="Names are nouns.",
                    verdict="pass",
                    reasoning="The name is a noun.",
                    evidence="name: Invoice",
                )
            ])


class _Checked(LLMValidated):
    _validation_rules: ClassVar[list[str]] = ["Each entry is one requirement.", "Names are nouns."]
    _skip_llm_validation: ClassVar[bool] = False

    @classmethod
    @override
    def _judge_rules(cls, data: str, rules: list[str]) -> list[RuleVerdict]:
        return [
            RuleVerdict(
                rule=rules[1],
                verdict="pass",
                reasoning="The name is a noun.",
                evidence="name: Invoice",
            ),
            RuleVerdict(
                rule=rules[0],
                verdict="fail",
                reasoning="The value has two requirements.",
                evidence="entry one; entry two",
            ),
        ]


class TestModelValidationRaisesStructuredFailure(unittest.TestCase):
    def test_the_model_validator_exposes_rule_failures(self):
        with self.assertRaises(PydanticValidationError) as ctx:
            _Checked()

        errors = ctx.exception.errors()
        self.assertEqual(len(errors), 1)
        original = errors[0].get("ctx", {}).get("error")
        self.assertIsInstance(original, RuleValidationError)
        assert isinstance(original, RuleValidationError)
        self.assertEqual(len(original.failures), 1)
        self.assertEqual(original.failures[0].rule, "Each entry is one requirement.")
        self.assertEqual(original.failures[0].evidence, "entry one; entry two")
        self.assertIn("Rule failed: Each entry is one requirement.", str(original))

    def test_it_is_still_a_validation_error(self):
        self.assertTrue(issubclass(RuleValidationError, ValidationError))


if __name__ == "__main__":
    unittest.main(verbosity=2)
