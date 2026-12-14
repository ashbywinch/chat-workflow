"""The transcript: PydanticAI's message list, projected for people and judges.

Pinned here: which parts become which entries, that thinking and tool traffic
survive the audit view, that the user view contains only what a person saw,
and that the stored form round-trips byte-for-byte.
"""

import json
import unittest
from typing import override

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from chat_workflow.models import Confirmation, Yes
from chat_workflow.session import Session, UserIO
from chat_workflow.session_log import SessionLog
from chat_workflow.transcript import TranscriptView, dump, entries, load, render, render_session_tree
from chat_workflow.transcript.recordview import render_record
from tests.conftest import make_valid_criteria


def _messages() -> list:
    return [
        ModelRequest(parts=[UserPromptPart("Grandma said so")]),
        ModelResponse(
            parts=[
                ThinkingPart("I should look this up"),
                ToolCallPart(tool_name="search", args={"query": "walter"}, tool_call_id="c1"),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="search", content={"hit": "the war record"}, tool_call_id="c1"),
                RetryFeedbackPart(content="the envelope is missing 'result'", retry=RetryInfo(cause="model_retry")),
            ]
        ),
        ModelResponse(parts=[TextPart("Rejected answer")]),
        ModelResponse(parts=[TextPart('{"intent": "success", "result": {"ok": true}}')]),
    ]


class TestDeliveredView(unittest.TestCase):
    def test_a_retried_answer_is_not_delivered(self):
        rejected = ToolCallPart(
            "continue",
            {"intent": "continue", "message": "What kind of work? What do you make?"},
        )
        accepted = ToolCallPart("continue", {"intent": "continue", "message": "What kind of work?"})
        messages = [
            ModelRequest(parts=[UserPromptPart("Start the conversation.")]),
            ModelResponse(parts=[rejected]),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="continue",
                        content="Ask one question.",
                        tool_call_id="a1",
                        outcome="retried",
                    )
                ]
            ),
            ModelResponse(parts=[accepted]),
        ]

        delivered = [text for kind, text in entries(messages, view=TranscriptView.DELIVERED)]

        self.assertEqual(delivered, ["What kind of work?"])


class TestEntries(unittest.TestCase):
    def test_each_part_is_its_own_kind(self):
        kinds = [kind for kind, _ in entries(_messages())]

        self.assertEqual(
            kinds,
            ["user", "thinking", "tool-call", "tool-return", "validation", "assistant", "output"],
        )

    def test_a_tool_call_carries_its_name_and_arguments(self):
        call = next(text for kind, text in entries(_messages()) if kind == "tool-call")

        self.assertIn("search", call)
        self.assertIn("walter", call)

    def test_the_final_structured_answer_is_output_not_a_turn(self):
        kinds = [kind for kind, _ in entries(_messages())]

        self.assertEqual(kinds.count("output"), 1)
        self.assertEqual(kinds.count("assistant"), 1)

    def test_a_confirmation_proposal_is_its_own_kind(self):
        """The framework's rendered result is not an assistant turn."""
        messages = [ModelResponse(parts=[TextPart("[proposal] What is it?\n- a list")])]

        result = entries(messages, view=TranscriptView.DELIVERED)

        self.assertEqual([(entry.kind, entry.text) for entry in result], [("proposal", "What is it?\n- a list")])
        self.assertEqual(render(messages, view=TranscriptView.DELIVERED), "[proposal]\nWhat is it?\n- a list")


class TestRender(unittest.TestCase):
    def test_the_audit_view_keeps_thinking_tools_and_retries(self):
        text = render(_messages())

        self.assertIn("[thinking]\nI should look this up", text)
        self.assertIn("[tool-call]", text)
        self.assertIn("[tool-return]", text)
        self.assertIn("[validation]", text)
        self.assertIn("missing 'result'", text)

    def test_the_user_view_is_only_what_a_person_saw(self):
        text = render(_messages(), view=TranscriptView.DELIVERED)

        self.assertIn("[user]\nGrandma said so", text)
        self.assertIn("[assistant]\nRejected answer", text)
        self.assertNotIn("thinking", text)
        self.assertNotIn("tool-call", text)
        self.assertNotIn("missing 'result'", text)
        self.assertNotIn("intent", text)

    def test_the_result_replaces_the_raw_answer(self):
        result = make_valid_criteria()

        audit = render(_messages(), result=result)
        audience = render(_messages(), view=TranscriptView.DELIVERED, result=result)

        self.assertIn("[structured-result]", audit)
        self.assertIn("budget", audit)
        self.assertNotIn('"intent": "success"', audit)
        self.assertIn("[structured-result]", audience)
        self.assertNotIn("budget", audience)

    def test_a_failed_run_keeps_its_last_answer_as_evidence(self):
        text = render(_messages())

        self.assertIn("[output]", text)
        self.assertIn('{"intent": "success", "result": {"ok": true}}', text)

    def test_a_rejected_envelope_is_not_a_turn(self):
        messages = [
            ModelRequest(parts=[UserPromptPart("Hi")]),
            ModelResponse(parts=[TextPart('{"intent": "success", "message": "rejected"}')]),
            ModelResponse(
                parts=[TextPart('{"response":"{\\"intent\\": \\"success\\", \\"message\\": \\"double\\"}"}')]
            ),
            ModelResponse(parts=[TextPart("What do you make?")]),
        ]

        text = render(messages, view=TranscriptView.DELIVERED)

        self.assertNotIn("rejected", text)
        self.assertNotIn("double", text)
        self.assertIn("What do you make?", text)

    def test_a_corrected_turn_is_not_a_delivered_turn(self):
        """A turn the framework corrected was never shown to the user."""
        messages = [
            ModelRequest(parts=[UserPromptPart("What do you make?")]),
            ModelResponse(parts=[TextPart('{"intent": "failure", "message": "I cannot."}')]),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        "You returned failure. Continue with what you were "
                        "given: propose the result, or ask the one question you "
                        "still need. Failure is only for a user who refuses to "
                        "engage or input that cannot be interpreted."
                    )
                ]
            ),
            ModelResponse(parts=[TextPart("How do you keep the list?")]),
        ]

        audit = render(messages)
        user = render(messages, view=TranscriptView.DELIVERED)

        self.assertIn("I cannot.", audit)
        self.assertNotIn("I cannot.", user)
        self.assertNotIn("You returned failure", user)
        self.assertIn("How do you keep the list?", user)

    def test_a_session_projects_each_step_separately(self):
        """The user view follows steps, not the concatenated log.

        Only the run's last answer used to be recognised as internal, so every
        earlier step's envelope and every chat-off derivation showed up as
        assistant turns the user never saw.
        """
        from chat_workflow.session_log import TranscriptSegment

        messages = [
            # Step 1: a chat step, ending in its own success envelope.
            ModelRequest(parts=[UserPromptPart("Hi")]),
            ModelResponse(parts=[TextPart("What do you make?")]),
            ModelResponse(parts=[TextPart('{"intent": "success", "result": {"step": "one"}}')]),
            # Step 2: a chat-off derivation. Nobody saw any of it.
            ModelRequest(parts=[UserPromptPart("No user is available.")]),
            ModelResponse(parts=[TextPart('{"intent": "success", "result": {"internal": true}}')]),
            # Step 3: the confirmation's first spoken turn.
            ModelResponse(parts=[TextPart("Here's what I've got so far.")]),
        ]
        segments = [
            TranscriptSegment(0, 3, chat=True),
            TranscriptSegment(3, 5, chat=False),
            TranscriptSegment(5, 6, chat=True),
        ]

        text = render(messages, view=TranscriptView.DELIVERED, segments=segments)

        self.assertIn("What do you make?", text)
        self.assertIn("Here's what I've got so far.", text)
        self.assertNotIn('"step": "one"', text)
        self.assertNotIn('"internal": true', text)
        self.assertNotIn("No user is available", text)

    def test_turns_between_steps_are_kept(self):
        """The composite's own messages sit between segments; the user saw them."""
        from chat_workflow.session_log import TranscriptSegment

        messages = [
            ModelResponse(parts=[TextPart("Let me understand how it fits.")]),
            ModelRequest(parts=[UserPromptPart("I write minutes.")]),
            ModelResponse(parts=[TextPart("Tell me more.")]),
            ModelResponse(parts=[TextPart("Now, what does it produce?")]),
        ]
        segments = [TranscriptSegment(1, 3, chat=True)]

        text = render(messages, view=TranscriptView.DELIVERED, segments=segments)

        self.assertIn("Let me understand how it fits.", text)
        self.assertIn("Tell me more.", text)
        self.assertIn("Now, what does it produce?", text)


class TestStoredForm(unittest.TestCase):
    def test_the_message_list_round_trips_byte_for_byte(self):
        messages = _messages()

        stored = dump(messages)
        again = load(stored)

        self.assertEqual(dump(again), stored)

    def test_thinking_and_tool_parts_survive_the_round_trip(self):
        again = load(dump(_messages()))
        kinds = [kind for kind, _ in entries(again)]

        self.assertIn("thinking", kinds)
        self.assertIn("tool-call", kinds)
        self.assertIn("tool-return", kinds)
        self.assertIn("validation", kinds)


class TestRetryArtifacts(unittest.TestCase):
    """A rejected output attempt is not shown twice."""

    def test_identical_consecutive_assistant_turns_are_one(self):
        messages = [
            ModelRequest.user_text_prompt("hello"),
            ModelResponse(parts=[TextPart("same words")]),
            ModelResponse(parts=[TextPart("same words")]),
            ModelResponse(parts=[TextPart("after")]),
        ]

        self.assertEqual(
            entries(messages),
            [
                ("user", "hello"),
                ("assistant", "same words"),
                ("assistant", "after"),
            ],
        )


class _IO(UserIO):
    @override
    def display(self, message: str) -> None:
        pass

    @override
    def prompt(self, label: str) -> str:
        return ""

    @override
    def confirm(self) -> Confirmation:
        return Yes()


class TestSessionTree(unittest.TestCase):
    """A tree renders each session with its own conversation and result."""

    def test_a_child_conversation_is_its_own_block(self):
        parent = Session(io=_IO(), state=SessionLog())
        parent.state.messages = [
            ModelRequest.user_text_prompt("parent question"),
            ModelResponse(parts=[TextPart("parent answer")]),
        ]
        parent.state.final_result = {"phase": "parent"}

        child = Session(io=_IO(), state=SessionLog(), parent=parent)
        parent.children.append(child)
        child.state.messages = [
            ModelRequest.user_text_prompt("child question"),
            ModelResponse(parts=[TextPart("child answer")]),
        ]
        child.state.final_result = {"phase": "child"}

        text = render_session_tree(parent)

        self.assertIn("parent question", text)
        self.assertIn("parent answer", text)
        self.assertIn('"phase": "parent"', text)
        self.assertIn("child question", text)
        self.assertIn("child answer", text)
        self.assertIn('"phase": "child"', text)
        self.assertLess(text.index("parent answer"), text.index("child question"))
        self.assertLess(text.index('"phase": "parent"'), text.index('"phase": "child"'))


class TestRecordView(unittest.TestCase):
    """The stored record renders either view from its one message list."""

    def test_the_record_renders_delivered_and_audit(self):
        messages = [
            ModelRequest(parts=[UserPromptPart("hello")]),
            ModelResponse(parts=[ThinkingPart("private reasoning"), TextPart("hi")]),
        ]
        record = {
            "sessions": [
                {"messages": json.loads(dump(messages)), "segments": [], "result": None}
            ]
        }

        delivered = render_record(record, TranscriptView.DELIVERED)
        audit = render_record(record, TranscriptView.AUDIT)

        self.assertIn("hello", delivered)
        self.assertIn("hi", delivered)
        self.assertNotIn("private reasoning", delivered)
        self.assertIn("private reasoning", audit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
