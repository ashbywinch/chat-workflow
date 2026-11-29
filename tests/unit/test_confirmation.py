"""A draft is confirmed by a typed yes, or corrected from a typed no."""

import unittest
from typing import Any, override

from chat_workflow import Confirmation, No, Yes
from chat_workflow.confirmation import ConfirmationOptions, confirm_draft
from chat_workflow.session import UserIO


class _Draft:
    """A minimal Renderable: what the user sees is its text."""

    def __init__(self, text: str) -> None:
        self.text = text

    def render(self, context) -> str:
        return self.text


class _IO(UserIO):
    def __init__(self, answers: list[Confirmation]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    @override
    def echo(self, message: str) -> None:
        pass

    @override
    def prompt(self, label: str) -> str:
        return ""

    @override
    def confirm(self, prompt: str) -> Confirmation:
        self.prompts.append(prompt)
        return self.answers.pop(0)


class _Session:
    io: UserIO

    def __init__(self, answers: list[Confirmation]) -> None:
        self._io = _IO(answers)
        self.io = self._io
        self.proposals: list[tuple[str, bool, str | None, bool]] = []

    @property
    def fake_io(self) -> _IO:
        return self._io

    def propose(
        self,
        result: Any,
        *,
        changed: bool = False,
        note: str | None = None,
        ask: bool = True,
    ) -> None:
        self.proposals.append((result.text, changed, note, ask))


class TestConfirmDraft(unittest.TestCase):
    def test_yes_accepts_without_calling_the_step(self):
        session = _Session([Yes()])

        def step(*, draft, session):
            raise AssertionError("a yes must not call the confirmation step")

        result = confirm_draft(session=session, draft=_Draft("one"), step=step)

        self.assertEqual(result.text, "one")
        self.assertEqual(session.proposals, [("one", False, None, False)])
        self.assertEqual(session.fake_io.prompts, ["Is this right?"])

    def test_no_then_yes_corrects_the_draft(self):
        session = _Session([No(reason="make it two"), Yes()])
        calls: list[str] = []

        def step(*, draft, session):
            calls.append(draft.text)
            return _Draft("two")

        result = confirm_draft(session=session, draft=_Draft("one"), step=step)

        self.assertEqual(result.text, "two")
        self.assertEqual(calls, ["one"])
        self.assertEqual(
            session.proposals,
            [("one", False, None, False), ("two", True, None, False)],
        )

    def test_two_corrections_then_yes(self):
        session = _Session([No(reason="two"), No(reason="three"), Yes()])
        replies = [_Draft("two"), _Draft("three")]

        def step(*, draft, session):
            return replies.pop(0)

        result = confirm_draft(session=session, draft=_Draft("one"), step=step)

        self.assertEqual(result.text, "three")
        self.assertEqual(
            [text for text, *_ in session.proposals], ["one", "two", "three"]
        )

    def test_the_last_rejection_returns_the_best_effort(self):
        session = _Session([No(reason="two"), No(reason="three")])

        def step(*, draft, session):
            return _Draft("two")

        result = confirm_draft(
            session=session,
            draft=_Draft("one"),
            step=step,
            options=ConfirmationOptions(max_changes=1),
        )

        self.assertEqual(result.text, "two")

    def test_the_initial_proposal_can_be_a_subset(self):
        session = _Session([Yes()])

        def step(*, draft, session):
            raise AssertionError("a yes must not call the step")

        result = confirm_draft(
            session=session,
            draft=_Draft("full set"),
            step=step,
            options=ConfirmationOptions(
                proposal=_Draft("new parts"),
                changed=True,
                note="Everything else stays as we agreed.",
            ),
        )

        self.assertEqual(result.text, "full set")
        self.assertEqual(
            session.proposals,
            [("new parts", True, "Everything else stays as we agreed.", False)],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
