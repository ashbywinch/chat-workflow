#!/usr/bin/env python3
"""Every step call is recorded in one call tree, root-owned by depth.

``Session.run`` used to be the only place that wrote ``final_result``, and a
composite step recorded no call at all. The evals and the CLI call decorated
steps directly, so the top-level call disappeared from the transcript while the
eval harness compensated with a ``given`` argument. The wrapper now opens a call
frame for every step; the depth-0 call owns the session result. These tests pin
the tree, the reused-session case the old "first step" proxy got wrong, both
renderers, and the absence of any harness-supplied context.
"""

import inspect
import unittest
from typing import override

from pydantic import BaseModel, Field
from pydantic_ai.models.function import FunctionModel

from chat_workflow import (
    Session,
    SessionLog,
    atomic_workflow_step,
    composite_workflow_step,
)
from chat_workflow.session import UserIO
from chat_workflow.transcript import TranscriptView, render_call_trace, render_session_tree
from tests.conftest import FakeConfig, ScriptedModel


class Draft(BaseModel):
    """A small artifact a scripted step returns."""

    text: str = Field(description="The draft text")


class _IO(UserIO):
    def __init__(self) -> None:
        self.echoes: list[str] = []
        self.answers: list[str] = []

    @override
    def display(self, message: str) -> None:
        self.echoes.append(message)

    @override
    def prompt(self, label: str) -> str:
        self.answers.append(label)
        return "yes"


@composite_workflow_step
def _opening_composite(*, session: Session, process_description: str) -> str:
    """Orchestrate nothing; record what the session was asked to do."""
    session.say("I will turn your notes into minutes.")
    return "the assembled workflow"


@composite_workflow_step
def _inner(*, session: Session, detail: str) -> str:
    """A nested composite with no turns of its own."""
    return f"inner {detail}"


@composite_workflow_step
def _outer(*, session: Session, process_description: str) -> str:
    """A composite that speaks around a nested call."""
    session.say("Let me hand this to the inner step.")
    result = _inner(detail=process_description, session=session)
    session.say("The inner step is done.")
    return result


def _qualified(func):
    return f"{func.__module__}.{func.__qualname__}"


@atomic_workflow_step
def _opening_atomic(*, session: Session, context: str) -> Draft:
    """Produce a draft from the context."""
    ...  # the decorator owns the conversation


def _scripted_session() -> Session:
    config = FakeConfig()
    config.model_client = FunctionModel(ScriptedModel([{"intent": "success", "result": {"text": "a draft"}}]))
    return Session(io=_IO(), state=SessionLog(), config=config)


class TestCallTree(unittest.TestCase):
    def test_a_root_call_owns_the_result_and_a_nested_call_does_not(self):
        session = Session(io=_IO(), state=SessionLog())
        root = session.state.open_call(step="Root.create", inputs={"process": "notes"}, chat=True)
        child = session.state.open_call(step="Child.create", inputs={"detail": "x"}, chat=True)

        session.state.close_call(child, output="child result")
        self.assertIsNone(session.state.final_result)
        session.state.close_call(root, output="root result")

        self.assertEqual(session.state.final_result, "root result")
        self.assertEqual(session.state.calls[child].depth, 1)
        self.assertEqual(session.state.calls[child].parent, root)
        self.assertEqual(session.state.calls[root].children, [child])

    def test_a_second_root_call_on_a_reused_session_still_owns_the_result(self):
        """The old "first step on a fresh session" proxy dropped this result."""
        session = Session(io=_IO(), state=SessionLog())
        session.say("a turn that came first")

        root = session.state.open_call(step="Later.create", inputs={"process": "more"}, chat=True)
        session.state.close_call(root, output="the second result")

        self.assertEqual(session.state.final_result, "the second result")
        self.assertEqual(session.state.calls[root].depth, 0)


class TestDirectComposite(unittest.TestCase):
    def test_a_composite_classmethod_keeps_its_decorator_markers(self):
        class Assembler:
            @composite_workflow_step
            @classmethod
            def assemble(cls, *, session: Session) -> str:
                return "assembled"

        self.assertTrue(getattr(Assembler.assemble, "_is_workflow", False))
        self.assertTrue(getattr(Assembler.assemble, "_is_workflow_step", False))
        self.assertFalse(getattr(Assembler.assemble, "_chat", True))

    def test_a_direct_composite_records_its_call_and_result(self):
        session = Session(io=_IO(), state=SessionLog())

        result = _opening_composite(process_description="sketchy meeting notes", session=session)

        self.assertEqual(result, "the assembled workflow")
        call = session.state.calls[-1]
        self.assertEqual(call.step, _qualified(_opening_composite))
        self.assertEqual(call.inputs, {"process_description": "sketchy meeting notes"})
        self.assertEqual(call.output, "the assembled workflow")
        self.assertEqual(call.depth, 0)
        self.assertEqual(session.state.final_result, "the assembled workflow")

    def test_a_reused_session_records_the_direct_composite_result(self):
        session = Session(io=_IO(), state=SessionLog())
        session.say("a turn that came first")

        _opening_composite(process_description="notes", session=session)

        self.assertEqual(session.state.final_result, "the assembled workflow")

    def test_the_call_trace_draws_composites_as_nested_frames(self):
        session = Session(io=_IO(), state=SessionLog())

        _outer(process_description="notes", session=session)

        trace = render_call_trace(session, result="inner notes")

        outer = _qualified(_outer)
        inner = _qualified(_inner)
        self.assertIn(f"[step] {outer} (chat-off)", trace)
        self.assertIn('"process_description": "notes"', trace)
        self.assertIn(f"[step] {inner} (chat-off)", trace)
        self.assertIn('"detail": "notes"', trace)
        self.assertIn('[result] result\n"inner notes"', trace)
        # The whole user conversation is present, in order: the composite's
        # lines around the inner call are turns the user saw.
        self.assertIn(f"[assistant] {outer}\nLet me hand this to the inner step.", trace)
        self.assertIn(f"[assistant] {outer}\nThe inner step is done.", trace)
        self.assertLess(
            trace.index("Let me hand this to the inner step."),
            trace.index(f"[step] {inner}"),
        )
        self.assertLess(
            trace.index(f"[end] {inner}"),
            trace.index("The inner step is done."),
        )

    def test_the_user_view_shows_the_composite_result_without_a_given_block(self):
        session = Session(io=_IO(), state=SessionLog())
        _opening_composite(process_description="notes", session=session)

        text = render_session_tree(session, view=TranscriptView.DELIVERED)

        self.assertIn("[assistant]\nI will turn your notes into minutes.", text)
        self.assertIn("[structured-result]", text)
        self.assertNotIn("[given]", text)
        self.assertNotIn("process_description", text)


class TestDirectAtomic(unittest.TestCase):
    def test_a_direct_atomic_step_records_its_call_and_result(self):
        session = _scripted_session()

        result = _opening_atomic(context="notes", session=session)

        self.assertEqual(result.text, "a draft")
        call = session.state.calls[-1]
        self.assertEqual(call.step, _qualified(_opening_atomic))
        self.assertEqual(call.inputs, {"context": "notes"})
        self.assertEqual(call.output, result)
        self.assertEqual(call.depth, 0)
        self.assertEqual(session.state.final_result, result)

    def test_the_user_view_shows_the_atomic_result(self):
        session = _scripted_session()
        _opening_atomic(context="notes", session=session)

        text = render_session_tree(session, view=TranscriptView.DELIVERED)

        self.assertIn("[structured-result]", text)
        self.assertNotIn("[given]", text)


class TestNoHarnessContext(unittest.TestCase):
    """The transcript takes no eval-supplied context: the log is the source."""

    def test_neither_renderer_accepts_a_given_argument(self):
        self.assertNotIn("given", inspect.signature(render_session_tree).parameters)
        self.assertNotIn("given", inspect.signature(render_call_trace).parameters)


if __name__ == "__main__":
    unittest.main(verbosity=2)
