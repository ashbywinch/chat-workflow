"""The judge's verdict is one typed result per rule: pass or fail, with reasoning and evidence."""

import unittest

from pydantic import ValidationError

from chat_workflow.mixins import RuleVerdict


def _verdict(**overrides):
    values = {
        "rule": "The name is a noun",
        "verdict": "pass",
        "reasoning": "'Invoice' is a noun naming the artifact.",
        "evidence": "name: Invoice",
    }
    values.update(overrides)
    return RuleVerdict.model_validate(values)


class TestTypedVerdict(unittest.TestCase):
    def test_a_fail_with_evidence_is_a_complete_result(self):
        verdict = _verdict(
            verdict="fail",
            reasoning="The name is an imperative verb phrase, not a noun.",
            evidence="name: GenerateInvoice",
        )

        self.assertEqual(verdict.rule, "The name is a noun")
        self.assertEqual(verdict.verdict, "fail")
        self.assertEqual(verdict.reasoning, "The name is an imperative verb phrase, not a noun.")
        self.assertEqual(verdict.evidence, "name: GenerateInvoice")

    def test_a_fail_without_evidence_is_rejected(self):
        with self.assertRaises(ValidationError):
            _verdict(verdict="fail", evidence="")

    def test_a_fail_without_reasoning_is_rejected(self):
        """The judge must say why; a verdict with only a quote is unreadable."""
        with self.assertRaises(ValidationError):
            RuleVerdict.model_validate(
                {
                    "rule": "The name is a noun",
                    "verdict": "fail",
                    "evidence": "name: GenerateInvoice",
                }
            )

    def test_evidence_is_one_string_not_a_list(self):
        with self.assertRaises(ValidationError):
            _verdict(evidence=["name: GenerateInvoice"])

    def test_reasoning_is_stored_apart_from_the_quote(self):
        verdict = _verdict(
            verdict="fail",
            reasoning="The name is an imperative verb phrase, not a noun.",
            evidence="name: GenerateInvoice",
        )

        self.assertNotEqual(verdict.reasoning, verdict.evidence)

    def test_evidence_keeps_every_violating_quote(self):
        verdict = _verdict(
            verdict="fail",
            reasoning="Two entries combine independent requirements.",
            evidence="entry one; entry two",
        )

        self.assertIn("entry one", verdict.evidence)
        self.assertIn("entry two", verdict.evidence)

    def test_a_pass_cannot_carry_a_correction(self):
        """A pass has nothing to fix; the judge does not propose repairs."""
        with self.assertRaises(ValidationError):
            _verdict(fix="rename it")

    def test_a_verdict_must_say_pass_or_fail(self):
        with self.assertRaises(ValidationError):
            _verdict(verdict="maybe")

    def test_an_explanation_field_is_not_accepted(self):
        """Reasoning is the explanation; a second prose field is malformed."""
        with self.assertRaises(ValidationError):
            _verdict(explanation="It is an action.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
