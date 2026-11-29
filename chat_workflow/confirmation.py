"""A result is shown, accepted, or corrected in the conversation that made it.

The confirmation is not a second step. It happens inside the atomic step's turn
loop: the result is rendered as the assistant's proposal, the user answers with
a typed yes or no, and a no puts the reason and one framework instruction into
the same conversation before the loop takes its next turn. The step's own brief
and rules stay in force; the confirmation adds no second brief to read.
"""

from __future__ import annotations

import types
import typing
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Protocol, TypeVar

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from .models import Confirmation, Yes
from .rendering import RenderContext, render_result
from .transcript import FrameworkTurn

if TYPE_CHECKING:
    from .session import Session

__all__ = ["ConfirmationPolicy", "confirmation_policy", "confirms"]

T = TypeVar("T")

def _element_type(result_type: Any) -> Any:
    """The record behind a result annotation: a model, or a list of one."""
    hint = result_type
    if typing.get_origin(hint) is typing.Annotated:
        hint = typing.get_args(hint)[0]
    origin = typing.get_origin(hint)
    if origin in (list, tuple):
        args = typing.get_args(hint)
        return args[0] if args else None
    if origin is types.UnionType:
        args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        return args[0] if len(args) == 1 else None
    return hint


def confirms(result_type: Any) -> bool:
    """Whether a step's result is something the user can be shown and accept.

    A result that renders itself is the artifact the step exists to produce; a
    result that does not (internal notes) was never the thing the user sees, so
    it is not a confirmation.
    """
    element = _element_type(result_type)
    return isinstance(element, type) and callable(getattr(element, "render", None))


class ConfirmationPolicy(Protocol):
    """What the turn loop needs to show a result and read the answer."""

    def ask(self, result: Any) -> Confirmation: ...


class _ProposeAndConfirm(Generic[T]):
    """Show one result, record the typed answer, and inject the correction.

    The policy appends to the step's own conversation, not to a parallel log:
    the proposal the user saw, their answer, and the framework instruction are
    turns the model must see. The session log is folded from that conversation
    when the step ends, so there is still one transcript.
    """

    # The one instruction the framework adds on a rejection. The proposal and
    # the user's answer are already in the conversation; this says only what
    # the context does not: the framework wants a correction, not a fresh
    # derivation.
    CORRECTION: ClassVar[str] = (
        "Correct the result with only the changes the user asked for. "
        "Do not re-derive or re-present it."
    )

    def __init__(
        self,
        *,
        session: Session,
        messages: list[ModelMessage],
        key: str,
        max_changes: int = 2,
    ) -> None:
        self._session = session
        self._messages = messages
        self._key = key
        self._max_changes = max_changes
        self._changes = 0
        # The rendering the user last rejected or accepted, for the
        # "unchanged draft finishes" rule.
        self._last_proposal: str | None = None

    def ask(self, result: T) -> Confirmation:
        text = render_result(result, RenderContext())
        if not text:
            return Yes()
        confirmed = self._session.state.confirmed.get(self._key)
        if text == self._last_proposal or text == confirmed:
            # The step returned the draft unchanged. The user has already
            # seen it: closing is the PRD's "unchanged draft finishes".
            self._remember(text)
            return Yes()

        self._last_proposal = text
        self._messages.append(ModelResponse(parts=[TextPart(text)]))
        self._session.raw_io.echo(f"\nAssistant: {text}")

        answer = self._session.raw_io.confirm()
        self._messages.append(
            ModelRequest(
                parts=[
                    UserPromptPart(
                        "Yes" if isinstance(answer, Yes) else f"No: {answer.reason}"
                    )
                ]
            )
        )

        if isinstance(answer, Yes):
            self._remember(text)
            return answer

        self._changes += 1
        if self._changes > self._max_changes:
            # The confirmation budget is spent; the last draft is the answer.
            self._remember(text)
            return Yes()

        self._messages.append(
            ModelRequest(parts=[UserPromptPart(FrameworkTurn.PREFIX + self.CORRECTION)])
        )
        return answer

    def _remember(self, text: str) -> None:
        self._session.state.confirmed[self._key] = text


def confirmation_policy(
    *,
    session: Session,
    messages: list[ModelMessage],
    key: str,
) -> ConfirmationPolicy:
    """The policy a chat-on step uses to show and confirm its result."""
    return _ProposeAndConfirm(session=session, messages=messages, key=key)
