"""The recursive Session and the session runner.

The wrapper runs the step under the session's budget. It does not greet or
sign off: the step's own prompt and turns are the conversation.
"""

import unittest
from typing import Any, cast, override

from pydantic_ai.usage import RunUsage

from chat_workflow import Config, Session, SessionLog
from chat_workflow.exceptions import MaxRetriesExceededError
from chat_workflow.session import UserIO
from chat_workflow.transcript import entries
from chat_workflow.workflow_step import WorkflowStep
from tests.conftest import (
    FakeConfig,
    make_conversation,
    make_valid_criteria,
    make_workflow_step_config,
)


class _IO(UserIO):
    def __init__(self) -> None:
        self.echoes: list[str] = []
        self.prompts: list[str] = []

    @override
    def display(self, message: str) -> None:
        self.echoes.append(message)

    @override
    def prompt(self, label: str) -> str:
        self.prompts.append(label)
        return "an answer"


def _session() -> Session:
    return Session(io=_IO(), state=SessionLog(), config=FakeConfig())


class TestRecursiveSession(unittest.TestCase):
    def test_spawn_creates_a_child_with_clean_context(self):
        root = _session()
        root.say("an earlier turn")

        child = root.spawn(title="Meeting")

        self.assertIs(child.parent, root)
        self.assertEqual(root.children, [child])
        self.assertEqual(child.state.messages, [])
        self.assertIs(child.device, root.device)
        self.assertIs(child.config, root.config)
        self.assertEqual(child.title, "Meeting")
        self.assertIsNot(child.state, root.state)

    def test_walk_returns_the_tree_in_spawn_order(self):
        root = _session()
        first = root.spawn(title="First")
        second = root.spawn(title="Second")
        grandchild = first.spawn(title="Grandchild")

        self.assertEqual(
            [item.id for item in root.walk()],
            [root.id, first.id, grandchild.id, second.id],
        )
        self.assertIs(root.child(grandchild.id), grandchild)

    def test_the_device_is_read_only_and_not_a_step_api(self):
        io = _IO()
        session = Session(io=io, state=SessionLog(), config=FakeConfig())

        self.assertIs(session.device, io)
        self.assertFalse(hasattr(session, "io"))
        self.assertFalse(hasattr(session, "raw_io"))
        descriptor = type(session).device
        self.assertIsInstance(descriptor, property)
        self.assertIsNone(descriptor.fset)

    def test_say_appends_an_assistant_turn_and_echoes(self):
        io = _IO()
        session = Session(io=io, state=SessionLog(), config=FakeConfig())

        session.say("Hi there!")

        self.assertEqual(len(session.state.messages), 1)
        self.assertTrue(any("Hi there!" in echo for echo in io.echoes))

    def test_run_makes_the_session_config_current_for_composite_work(self):
        """A judged model assembled between steps sees the caller's config."""
        config = FakeConfig()
        session = Session(io=_IO(), state=SessionLog(), config=config)
        seen: list[Any] = []

        def step(*, session: Session) -> str:
            seen.append(Config.current())
            return "done"

        session.run(step)

        self.assertEqual(seen, [config])


class TestCompletion(unittest.TestCase):
    """A success carries the result; there is no success message to read."""

    def test_a_chat_on_success_does_not_speak_a_message(self):
        session = _session()
        conversation = make_conversation([{"intent": "success", "result": make_valid_criteria().model_dump()}])
        workflow = WorkflowStep(config=make_workflow_step_config(conversation=conversation))

        result = session._run_step(workflow, chat=True)

        self.assertTrue(result.is_complete)
        self.assertIsNone(result.message)
        self.assertFalse(any(kind == "assistant" for kind, _ in entries(session.state.messages)))

    def test_a_chat_off_success_does_not_speak_a_message(self):
        session = _session()
        conversation = make_conversation([{"intent": "success", "result": make_valid_criteria().model_dump()}])
        workflow = WorkflowStep(config=make_workflow_step_config(conversation=conversation))

        result = session._run_step(workflow, chat=False)

        self.assertTrue(result.is_complete)
        self.assertIsNone(result.message)
        self.assertFalse(any(kind == "assistant" for kind, _ in entries(session.state.messages)))

    def test_a_chat_off_step_cannot_continue(self):
        """The chat-off output shape has no continue, so a question is rejected."""
        session = _session()
        conversation = make_conversation([{"intent": "continue", "message": "Which format?"}])
        workflow = WorkflowStep(
            config=make_workflow_step_config(conversation=conversation),
            chat=False,
        )

        with self.assertRaises(MaxRetriesExceededError):
            session._run_step(workflow, chat=False)

        # The initial request plus the output retries; the schema never accepts
        # a continue.
        self.assertEqual(len(conversation.script.calls), 3)


class _ChatOffStep:
    """A step with no user of its own."""

    _chat = False

    def __call__(self, *, session: Session) -> str:
        session.say("a step with nothing to ask")
        return "done"


class TestRunSession(unittest.TestCase):
    def test_converse_runs_the_step_and_sets_the_final_result(self):
        session = _session()
        seen: dict[str, bool] = {}

        def step(*, session: Session) -> str:
            seen["active"] = session.active
            session.say("a turn the step took")
            return "the result"

        result = session.run(step)

        self.assertEqual(result, "the result")
        self.assertTrue(seen["active"])
        self.assertFalse(session.active)
        self.assertEqual(session.state.final_result, "the result")

    def test_a_chat_off_step_runs_the_same_way(self):
        session = _session()
        step = _ChatOffStep()

        result = session.run(step)

        self.assertEqual(result, "done")
        self.assertEqual(session.state.final_result, "done")

    def test_a_segment_records_the_prompt_the_step_sent(self):
        """The run record can show the prompt without reconstructing it."""
        workflow = cast(Any, _StubWorkflow())
        log = SessionLog()

        log.record_step(workflow)

        self.assertEqual(log.calls[-1].prompt, "the prompt the step sent")


class _StubWorkflow:
    """The attributes a recorded step exposes; only the prompt is asserted."""

    initial_message_count = 0
    chat = True
    step_name = "Step.create"
    step_inputs: dict[str, object] = {}
    usage = RunUsage()
    turn_count = 0
    model = "test"
    prompt = "the prompt the step sent"


if __name__ == "__main__":
    unittest.main(verbosity=2)
