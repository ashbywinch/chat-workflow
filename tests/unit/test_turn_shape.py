"""A turn says only what its shape can say, and does not repeat itself.

There is no runtime text check: a lead-in or a repeat is a prompt defect the
judge reads in the transcript.
"""

import unittest

from chat_workflow import WorkflowStepFailedError
from chat_workflow.workflow_step import WorkflowStep
from tests.conftest import make_conversation, make_workflow_step_config


class TestTurnShape(unittest.TestCase):
    """A turn says what its shape can say, and does not repeat itself."""

    def test_an_identical_continue_is_returned_as_is(self):
        """There is no runtime repetition guard: the judge reads the transcript."""
        conversation = make_conversation(
            [
                {"intent": "continue", "message": "What do you make?"},
                {"intent": "continue", "message": "What do you make?"},
            ]
        )
        workflow = WorkflowStep(config=make_workflow_step_config(conversation=conversation))

        first = workflow.process_turn("go")
        second = workflow.process_turn("a list")

        self.assertEqual(first.message, "What do you make?")
        self.assertEqual(second.message, "What do you make?")
        self.assertEqual(len(conversation.script.calls), 2)

    def test_a_continue_that_leads_into_content_is_returned_as_is(self):
        """A lead-in is a content defect, not a text shape the runtime can
        interpret; the contract is in the prompt."""
        conversation = make_conversation([{"intent": "continue", "message": "Here's the structure:"}])
        workflow = WorkflowStep(config=make_workflow_step_config(conversation=conversation))

        result = workflow.process_turn("go")

        self.assertEqual(result.message, "Here's the structure:")
        self.assertEqual(len(conversation.script.calls), 1)

    def test_a_failure_stops_the_step(self):
        conversation = make_conversation([{"intent": "failure", "message": "I cannot do this."}])
        workflow = WorkflowStep(config=make_workflow_step_config(conversation=conversation))

        with self.assertRaises(WorkflowStepFailedError):
            workflow.process_turn("go")

        self.assertEqual(len(conversation.script.calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
