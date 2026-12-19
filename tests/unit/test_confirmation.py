"""A result is confirmed in the conversation that produced it."""

import unittest
from typing import override

from pydantic import BaseModel
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.usage import RunUsage

from chat_workflow import (
    AgentIntent,
    Confirmation,
    FrameworkMessage,
    ModelTurn,
    No,
    SessionLog,
    Success,
    TurnResult,
    WorkflowStep,
    Yes,
)
from chat_workflow.confirmation import (
    ConfirmationContext,
    confirmation_policy,
    confirms,
)
from chat_workflow.rendering import Renderable, RenderContext, RenderError
from chat_workflow.session import UserIO
from chat_workflow.transcript import conversation_messages, entries, render
from tests.conftest import make_workflow_step_config


class _Artifact(Renderable):
    """A record that renders itself: the thing a user can be shown."""

    text: str

    @override
    def render(self, context: RenderContext) -> str:
        return self.text


class _Notes(BaseModel):
    """An internal result: it has no user-facing rendering."""

    notes: str


class _IO(UserIO):
    def __init__(self, answers: list[Confirmation]) -> None:
        self.answers = list(answers)
        self.echoes: list[str] = []
        self.confirmations = 0

    @override
    def display(self, message: str) -> None:
        self.echoes.append(message)

    @override
    def prompt(self, label: str) -> str:
        return ""

    @override
    def confirm(self) -> Confirmation:
        self.confirmations += 1
        return self.answers.pop(0)


class _Session:
    def __init__(self, answers: list[Confirmation]) -> None:
        self._io = _IO(answers)
        self.state = SessionLog()

    @property
    def fake_io(self) -> _IO:
        return self._io


class TestConfirms(unittest.TestCase):
    def test_a_renderable_result_is_confirmed(self):
        self.assertTrue(confirms(_Artifact))
        self.assertTrue(confirms(list[_Artifact]))

    def test_an_internal_result_is_not_confirmed(self):
        self.assertFalse(confirms(_Notes))
        self.assertFalse(confirms(list[_Notes]))


class TestConfirmationInstructions(unittest.TestCase):
    def test_the_instruction_states_the_two_endings(self):
        self.assertIn("kind='yes'", ConfirmationContext.INSTRUCTIONS)
        self.assertIn("kind='no'", ConfirmationContext.INSTRUCTIONS)
        self.assertIn("specific change", ConfirmationContext.INSTRUCTIONS)
        self.assertIn(
            "Do not answer kind='no' while saying the proposal is correct",
            ConfirmationContext.INSTRUCTIONS,
        )


class TestProposeAndConfirm(unittest.TestCase):
    def _policy(self, session: _Session, key: str = "step"):
        self.messages = []
        return confirmation_policy(
            io=session.fake_io,
            confirmed=session.state.confirmed,
            messages=self.messages,
            key=key,
        )

    def test_yes_shows_the_proposal_and_records_the_answer(self):
        session = _Session([Yes()])
        policy = self._policy(session)

        answer = policy.ask(_Artifact(text="the draft"))

        self.assertIsInstance(answer, Yes)
        self.assertEqual(session.fake_io.confirmations, 1)
        self.assertTrue(any("the draft" in echo for echo in session.fake_io.echoes))
        self.assertEqual(session.state.confirmed["step"], "the draft")
        messages = self.messages
        self.assertEqual(len(messages), 2)
        self.assertEqual(render(messages), "[proposal]\nthe draft\n---\n[user]\nYes")

    def test_the_stored_proposal_carries_its_marker(self):
        """The model reads the marked proposal; the user sees the plain rendering."""
        session = _Session([Yes()])
        policy = self._policy(session)

        policy.ask(_Artifact(text="the draft"))

        self.assertEqual(self.messages[0].parts[0].content, "[proposal] the draft")

    def test_no_records_the_answer_and_the_framework_correction(self):
        session = _Session([No(reason="make it shorter")])
        policy = self._policy(session)

        answer = policy.ask(_Artifact(text="the draft"))

        self.assertIsInstance(answer, No)
        self.assertNotIn("step", session.state.confirmed)
        messages = self.messages
        self.assertEqual(
            render(messages),
            "[proposal]\nthe draft\n---\n[user]\nNo: make it shorter\n---\n"
            "[framework]\nCorrect the result with only the changes the user asked for. "
            "Do not re-derive or re-present it. Never invent a value.",
        )
        self.assertEqual(entries(messages)[-1].kind, "framework")
        # The correction is a framework turn in the record; it is not part
        # of the visible context a later step receives.
        visible = conversation_messages(messages)
        self.assertTrue(any("No: make it shorter" in str(m) for m in visible))
        self.assertFalse(any(FrameworkMessage.PREFIX in str(message) for message in visible))
        framework_parts = [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, UserPromptPart) and FrameworkMessage.PREFIX in str(part.content)
        ]
        self.assertEqual(len(framework_parts), 1)
        self.assertEqual(
            framework_parts[0].content,
            FrameworkMessage(text=FrameworkMessage.CORRECTION).wire(),
        )

    def test_an_unchanged_draft_closes_after_a_rejection(self):
        session = _Session([No(reason="change it"), Yes()])
        policy = self._policy(session)

        policy.ask(_Artifact(text="the draft"))
        answer = policy.ask(_Artifact(text="the draft"))

        self.assertIsInstance(answer, Yes)
        self.assertEqual(session.fake_io.confirmations, 1)

    def test_a_previously_confirmed_draft_does_not_ask_again(self):
        session = _Session([Yes()])
        session.state.confirmed["step"] = "the draft"
        policy = self._policy(session)

        answer = policy.ask(_Artifact(text="the draft"))

        self.assertIsInstance(answer, Yes)
        self.assertEqual(session.fake_io.confirmations, 0)

    def test_an_empty_result_fails_fast(self):
        session = _Session([])
        policy = self._policy(session)

        with self.assertRaises(RenderError):
            policy.ask(_Artifact(text=""))

        self.assertEqual(session.fake_io.confirmations, 0)
        self.assertEqual(self.messages, [])

    def test_an_empty_rendering_is_rejected_for_correction(self):
        session = _Session([Yes()])
        conversation = _Conversation(
            [
                Success(intent=AgentIntent.SUCCESS, result=_Artifact(text="")),
                Success(intent=AgentIntent.SUCCESS, result=_Artifact(text="the draft")),
            ]
        )
        workflow = WorkflowStep(
            config=make_workflow_step_config(
                response_model_override=_Artifact,
                conversation=conversation,
                on_success=lambda response: TurnResult[_Artifact].success(response.result),
                confirmation=ConfirmationContext(
                    io=session.fake_io,
                    confirmed=session.state.confirmed,
                    key="step",
                    result_type=_Artifact,
                ),
            )
        )

        result = workflow.process_turn("start")

        assert result.result is not None
        self.assertEqual(result.result.text, "the draft")
        self.assertEqual(conversation.prompts, ["start", None])
        self.assertEqual(session.fake_io.confirmations, 1)
        self.assertIn("rendered nothing", render(workflow.messages))

    def test_the_framework_message_is_a_framework_turn(self):
        session = _Session([No(reason="change it")])
        policy = self._policy(session)

        policy.ask(_Artifact(text="the draft"))

        last = self.messages[-1]
        self.assertIsInstance(last, ModelRequest)
        text = str(last)
        self.assertIn(FrameworkMessage.PREFIX, text)


class _Conversation:
    """A Conversation fake: it replays successes and records the prompts."""

    def __init__(self, outputs) -> None:
        self.outputs = list(outputs)
        self.messages = []
        self.transcript = self.messages
        self.prompts = []

    def bind_budget(self, budget):
        self._budget = budget

    def send(self, prompt=None, *, final_turn=False, chat_off=False):
        if getattr(self, "_budget", None) is not None:
            self._budget.take()
        self.prompts.append(prompt)
        index = min(len(self.prompts) - 1, len(self.outputs) - 1)
        return ModelTurn(output=self.outputs[index], messages=[], usage=RunUsage())


class TestTheTurnLoop(unittest.TestCase):
    def test_a_rejection_continues_the_same_step(self):
        session = _Session([No(reason="make it two"), Yes()])
        conversation = _Conversation(
            [
                Success(intent=AgentIntent.SUCCESS, result=_Artifact(text="one")),
                Success(intent=AgentIntent.SUCCESS, result=_Artifact(text="two")),
            ]
        )
        workflow = WorkflowStep(
            config=make_workflow_step_config(
                response_model_override=_Artifact,
                conversation=conversation,
                on_success=lambda response: TurnResult[_Artifact].success(response.result),
                confirmation=ConfirmationContext(
                    io=session.fake_io,
                    confirmed=session.state.confirmed,
                    key="step",
                    result_type=_Artifact,
                ),
            )
        )

        result = workflow.process_turn("start")

        self.assertIsNotNone(result.result)
        self.assertEqual(result.result.text, "two")
        self.assertEqual(workflow.turn_count, 2)
        self.assertEqual(conversation.prompts, ["start", None])
        self.assertEqual(session.fake_io.confirmations, 2)
        self.assertIn("No: make it two", render(workflow.messages))
        self.assertIn("[framework]", render(workflow.messages))


if __name__ == "__main__":
    unittest.main(verbosity=2)
