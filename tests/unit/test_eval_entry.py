"""The eval report line is one format, written and parsed by the same type."""

import unittest

from scripts.eval_reporting import EvalEntry


class TestEvalEntry(unittest.TestCase):
    def test_a_record_round_trips_through_its_line(self):
        entry = EvalEntry.record(
            test_name=(
                "tests.evals.single.test_conversation_quality_evals."
                "TestJargonFreeEval.test_output_jargon_free"
            ),
            duration_s=42.0,
            agent_tok=1200,
            judge_tok=300,
        )

        self.assertEqual(EvalEntry.from_line(entry.to_line()), entry)

    def test_a_line_without_agent_and_judge_counts_still_parses(self):
        entry = EvalEntry.from_line("  [old.test] 10s 123 tok")

        assert entry is not None
        self.assertEqual(entry.agent_tok, 123)
        self.assertEqual(entry.judge_tok, 0)
        self.assertEqual(entry.total_tok, 123)

    def test_a_recovered_line_is_not_a_report_entry(self):
        self.assertIsNone(EvalEntry.from_line("  [recovered] test: 2 validation correction(s)"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
