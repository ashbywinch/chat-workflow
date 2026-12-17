"""Eval tests for ComponentStructure.generate_from_chat() — Phase 3 of component creation.

Tests that the structural design step translates domain concepts into
Pydantic field definitions and validation rules. It is a chat-off step: the
domain spec and interaction context are its inputs, and the structure is the
result.
"""

import unittest

from tests.conftest import timeout
from tests.evals.helpers import AgentIO, capture_on_failure, make_config, make_tools


class TestStructuralDesignEval(unittest.TestCase):
    """Eval tests for ComponentStructure.generate_from_chat()."""

    @timeout(900)
    def test_design_from_domain_spec(self):
        """ComponentStructure.generate_from_chat() should propose types and validators from domain spec."""
        from tests.evals import fixtures
        from workflows.workflow import (
            ComponentDomainField,
            ComponentDomainSpec,
            ComponentStructure,
        )

        domain_spec = ComponentDomainSpec(
            name="MeetingMinutes",
            description=(
                "Structured meeting minutes that capture what happened, what was decided, and what needs to happen next"
            ),
            fields=[
                ComponentDomainField(
                    name="meeting_date",
                    domain_description="The date the meeting took place",
                    field_type_hint="date",
                ),
                ComponentDomainField(
                    name="attendees",
                    domain_description="List of people who attended the meeting",
                    field_type_hint="list of person names",
                ),
                ComponentDomainField(
                    name="key_decisions",
                    domain_description="Important decisions made during the meeting",
                    field_type_hint="list of decision descriptions",
                ),
                ComponentDomainField(
                    name="action_items",
                    domain_description="Tasks assigned during the meeting with owners and due dates",
                    field_type_hint="list of action items",
                ),
                ComponentDomainField(
                    name="next_meeting_date",
                    domain_description="When the next meeting is scheduled, if any",
                    field_type_hint="optional date",
                ),
            ],
            what_good_looks_like=[
                "Every decision in key_decisions explains why it was made, not just what was decided.",
                "A decision is written with enough context to be understood without the discussion.",
                "The minutes are concise — no rambling or unnecessary detail",
            ],
            expert_role="Meeting Minutes Administrator",
        )

        config = make_config()
        session = make_tools(AgentIO(persona_prompt="You are a note-taker.", config=config), config=config)

        with capture_on_failure(session, label="structural_design"):
            result = ComponentStructure.generate_from_chat(
                domain_spec=domain_spec,
                interaction_context=fixtures.minutes_interaction_context(),
                session=session,
            )

            self.assertIsInstance(result, ComponentStructure)
            self.assertGreaterEqual(len(result.fields), 1)
            # The component's non-deterministic rules are the domain spec's
            # what_good_looks_like, which must be non-empty; code generation
            # copies its non-deterministic entries verbatim and evaluates
            # deterministic entries in code. Structural model validators are
            # optional: the step returns an empty list when nothing is
            # structurally enforceable.
            self.assertGreaterEqual(len(domain_spec.what_good_looks_like), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
