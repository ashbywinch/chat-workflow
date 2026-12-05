"""Eval tests for ComponentInteractionContext.generate_from_chat() — Phase 1 of component creation.

Tests that the interaction context agent can understand how the user wants
the assistant to behave during artifact creation, through conversation with
a user who knows their domain but not code.
"""

import unittest

from tests.conftest import timeout


class TestInteractionGatheringEval(unittest.TestCase):
    """Eval tests for ComponentInteractionContext.generate_from_chat()."""

    @timeout(900)
    def test_gather_interaction_context(self):
        """ComponentInteractionContext.generate_from_chat() should probe for interaction preferences."""
        from tests.evals import fixtures
        from tests.evals.helpers import run_multi_turn_eval
        from workflows.workflow import ComponentInteractionContext

        requirements = fixtures.meeting_minutes_spec()

        user_persona = (
            "You are a busy meeting coordinator who manages weekly team meetings. "
            "You have been doing this for years and have strong opinions about how "
            "the process should work.\n\n"
            "You want the assistant helping you create meeting minutes to always "
            "capture decisions with enough context — you hate it when someone reads "
            "the minutes later and can't figure out why a decision was made. You also "
            "want the assistant to proactively suggest action item owners based on "
            "what was discussed, because you often forget who volunteered for what. "
            "You prefer a professional but friendly tone — this is work, not a chat "
            "with friends. And you've noticed that people often forget to list all "
            "attendees or write action items without clear owners, so you want the "
            "assistant to watch for those mistakes.\n\n"
            "But you know absolutely NOTHING about programming, prompts, code, or "
            "technical concepts. If the person you're talking to uses technical jargon, "
            "ask them to explain in plain language.\n\n"
            "Respond helpfully but don't repeat yourself. If you already told someone "
            "something, don't re-confirm it. If they propose something reasonable, "
            "confirm it and move on."
        )

        judge_rules = {
            "Starts unstructured": (
                "The agent's first substantive turn is a conversation about the "
                "context of the user's need for the component — what they want it "
                "to help with and why — not a questionnaire."
            ),
            "Covers what to prioritise": (
                "The agent learns what we must prioritise as we build the "
                "component, in the user's terms."
            ),
            "Covers where expertise helps": (
                "The agent learns where the assistant's expertise will help — "
                "what the user may not know they need."
            ),
            "Covers tone and pain points": (
                "The agent learns any preference about the tone or approach of the "
                "assistant, and what is particularly painful or difficult in the "
                "user's current process."
            ),
            "Fits the output after listening": (
                "Only after the user has explained their need does the agent fit "
                "what they said into the output and show it for confirmation; it "
                "does not open with the output."
            ),
            "Uses domain language not code": (
                "The agent phrased everything in domain terms — never about "
                "prompts, code, or implementation."
            ),
        }

        result = run_multi_turn_eval(
            model_method=ComponentInteractionContext.generate_from_chat,
            method_kwargs=dict(
                requirements=requirements,
                analysis=fixtures.meeting_analysis(),
                outputs=[fixtures.meeting_minutes_deliverable()],
                max_turns=12,
            ),
            user_persona=user_persona,
            judge_rules=judge_rules,
        )
        self.assertIsInstance(result, ComponentInteractionContext)
        # Should have at least some interaction preferences gathered
        self.assertGreaterEqual(len(result.must_prioritize), 1)
        self.assertGreaterEqual(len(result.auto_suggest), 1)
        self.assertGreaterEqual(len(result.user_pain_points), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
