#!/usr/bin/env python3
"""The call trace is the judge's view: one regular block per origin.

Every block is ``[origin] label`` followed by its content. Only ``user`` and
``assistant`` are conversational turns; ``step-input``, ``step-output`` and
``result`` are typed values. The trace must make that distinction impossible to
misread, and show which step owns each turn.
"""

import unittest
from typing import override

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)

from chat_workflow.session import Session, UserIO
from chat_workflow.session_log import SessionLog, StepCall, TranscriptSegment
from chat_workflow.transcript import conversation_messages, render_call_trace


class _IO(UserIO):
    @override
    def display(self, message: str) -> None:
        pass

    @override
    def prompt(self, label: str) -> str:
        return ""


def _session(log: SessionLog) -> Session:
    return Session(io=_IO(), state=log)


def _call(**values) -> StepCall:
    return StepCall(**values)


class TestCallTrace(unittest.TestCase):
    def test_each_block_names_its_origin_and_owning_step(self):
        log = SessionLog()
        log.messages = [
            ModelRequest.user_text_prompt("Team events are chaos"),
            ModelResponse(parts=[TextPart("What do you make?")]),
            ModelResponse(parts=[TextPart("Here's what I've got so far.")]),
            ModelRequest.user_text_prompt("Yeah, that's it"),
            ModelRequest.user_text_prompt("Start the conversation"),
            ModelResponse(parts=[TextPart("I have what I need.")]),
        ]
        log.calls = [
            _call(
                step="a_step",
                inputs={"process_description": ""},
                output={"notes": "Team events are chaos"},
                start=0,
                end=2,
            ),
            _call(
                step="sign_off",
                inputs={},
                output={"text": "I have what I need."},
                chat=False,
                start=4,
                end=6,
            ),
        ]
        log.segments = [
            TranscriptSegment(0, 2, chat=True, call=0),
            TranscriptSegment(4, 6, chat=False, call=1),
        ]

        trace = render_call_trace(
            _session(log),
            result={"steps": ["Find a time"]},
            title="generate_from_chat",
        )

        self.assertIn("[trace] generate_from_chat", trace)

        self.assertIn("[step] a_step", trace)
        self.assertIn("[step-input] a_step", trace)
        self.assertIn('"process_description": ""', trace)
        self.assertIn("[user] a_step\nTeam events are chaos", trace)
        self.assertIn("[assistant] a_step\nWhat do you make?", trace)
        self.assertIn("[step-output] a_step", trace)
        self.assertIn('"notes": "Team events are chaos"', trace)
        self.assertIn("[end] a_step", trace)

        # The caller's own turns sit between the steps, not inside either.
        self.assertIn("[assistant] caller\nHere's what I've got so far.", trace)
        self.assertIn("[user] caller\nYeah, that's it", trace)

        self.assertIn("[step] sign_off (chat-off)", trace)
        self.assertNotIn("[user] sign_off", trace)
        self.assertNotIn("[assistant] sign_off", trace)
        self.assertIn("[step-output] sign_off", trace)
        self.assertIn('"text": "I have what I need."', trace)

        self.assertIn("[result] generate_from_chat", trace)

    def test_a_composite_contains_its_child_blocks(self):
        log = SessionLog()
        log.messages = [
            ModelResponse(parts=[TextPart("Let me gather the component.")]),
            ModelRequest.user_text_prompt("The user's answer"),
            ModelResponse(parts=[TextPart("The child's result.")]),
            ModelResponse(parts=[TextPart("Here is the assembled workflow.")]),
        ]
        root = _call(
            step="Workflow.create",
            inputs={"process_description": "minutes"},
            output={"components": ["Minutes"]},
            chat=False,
            composite=True,
            start=0,
            end=4,
        )
        child = _call(
            step="Component.create",
            inputs={"requirements": "Minutes"},
            output={"name": "Minutes"},
            depth=1,
            parent=0,
            start=1,
            end=3,
        )
        root.children = [1]
        log.calls = [root, child]
        log.segments = [TranscriptSegment(1, 3, chat=True, call=1)]

        trace = render_call_trace(_session(log))

        self.assertIn("[step] Workflow.create", trace)
        self.assertIn("[step] Component.create", trace)
        self.assertIn('"process_description": "minutes"', trace)
        self.assertIn('"requirements": "Minutes"', trace)

        # The composite's own turns are the gaps around its child call; the
        # whole user conversation is present, in order.
        self.assertIn("[assistant] Workflow.create\nLet me gather the component.", trace)
        self.assertIn("[assistant] Workflow.create\nHere is the assembled workflow.", trace)
        self.assertLess(
            trace.index("Let me gather the component."),
            trace.index("[step] Component.create"),
        )
        self.assertLess(
            trace.index("[end] Component.create"),
            trace.index("Here is the assembled workflow."),
        )
        # The child's turns are its slice.
        self.assertIn("[user] Component.create\nThe user's answer", trace)
        self.assertIn("[assistant] Component.create\nThe child's result.", trace)

        # The child sits between the root's start and its output.
        self.assertLess(
            trace.index("[step] Workflow.create"),
            trace.index("[step] Component.create"),
        )
        self.assertLess(
            trace.index("[end] Component.create"),
            trace.index("[step-output] Workflow.create"),
        )
        self.assertLess(
            trace.index("[step-output] Workflow.create"),
            trace.index("[end] Workflow.create"),
        )

    def test_inherited_history_is_only_the_visible_conversation(self):
        """The next step gets user text, assistant text and continue questions.

        It must not inherit the previous step's system prompt, success tool
        call, thinking, or framework prompts: those are protocol, not turns the
        user saw.
        """
        messages = [
            ModelRequest(
                parts=[
                    SystemPromptPart("Open the conversation and greet."),
                    UserPromptPart("Start the conversation."),
                ]
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        "success",
                        {"intent": "success", "result": {"text": "Hi there!"}},
                    )
                ]
            ),
            ModelResponse(parts=[TextPart("Hi there!")]),
            ModelRequest.user_text_prompt("Team events are chaos"),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        "continue",
                        {"intent": "continue", "message": "What do you make?"},
                    )
                ]
            ),
            ModelResponse(parts=[ThinkingPart("A private thought.")]),
        ]

        visible = conversation_messages(messages)

        self.assertEqual(len(visible), 3)
        self.assertIsInstance(visible[0].parts[0], TextPart)
        self.assertEqual(visible[0].parts[0].content, "Hi there!")
        self.assertIsInstance(visible[1].parts[0], UserPromptPart)
        self.assertEqual(
            visible[1].parts[0].content, "Team events are chaos"
        )
        self.assertIsInstance(visible[2].parts[0], TextPart)
        self.assertEqual(visible[2].parts[0].content, "What do you make?")
        self.assertFalse(
            any(
                isinstance(part, (SystemPromptPart, ToolCallPart, ThinkingPart))
                for message in visible
                for part in message.parts
            )
        )

    def test_a_chat_step_with_no_turns_has_no_turn_blocks(self):
        log = SessionLog()
        log.messages = []
        log.calls = [_call(step="empty", inputs={}, start=0, end=0)]
        log.segments = [TranscriptSegment(0, 0, chat=True, call=0)]

        trace = render_call_trace(_session(log))

        self.assertIn("[step] empty", trace)
        self.assertNotIn("[user] empty", trace)
        self.assertNotIn("[assistant] empty", trace)
        self.assertIn("[step-output] empty\n(none)", trace)


class TestLevelOnlyContext(unittest.TestCase):
    def test_a_nested_step_conversation_is_not_replayed_to_its_sibling(self):
        messages = [
            ModelResponse(parts=[TextPart("greeting")]),
            ModelRequest.user_text_prompt("hello"),
            ModelResponse(parts=[TextPart("child question")]),
            ModelRequest.user_text_prompt("child answer"),
            ModelResponse(parts=[TextPart("summary")]),
        ]
        segments = [TranscriptSegment(start=2, end=4)]

        visible = conversation_messages(
            messages, segments=segments, level_only=True
        )

        text = " ".join(str(message) for message in visible)
        self.assertIn("greeting", text)
        self.assertIn("hello", text)
        self.assertIn("summary", text)
        self.assertNotIn("child question", text)
        self.assertNotIn("child answer", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
