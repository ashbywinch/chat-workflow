"""ProposeAndConfirm: show one result, record the typed answer, inject the correction."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from ..models import Confirmation, FrameworkMessage, ProposalMessage, Yes
from ..rendering import RenderContext, RenderError, render_result
from .confirmationio import ConfirmationIO
from .confirmationpolicy import ConfirmationPolicy

__all__ = ["confirmation_policy"]

T = TypeVar("T")


class _ProposeAndConfirm(Generic[T]):
    """Show one result, record the typed answer, and inject the correction.

    The policy appends to the step's own conversation, not to a parallel log:
    the proposal the user saw, their answer, and the framework instruction are
    turns the model must see. The session log is folded from that conversation
    when the step ends, so there is still one transcript.
    """

    def __init__(
        self,
        *,
        io: ConfirmationIO,
        confirmed: dict[str, str],
        messages: list[ModelMessage],
        key: str,
        max_changes: int = 2,
    ) -> None:
        self._io: ConfirmationIO = io
        self._confirmed: dict[str, str] = confirmed
        self._messages: list[ModelMessage] = messages
        self._key: str = key
        self._max_changes: int = max_changes
        self._changes: int = 0
        # The rendering the user last rejected or accepted, for the
        # "unchanged draft finishes" rule.
        self._last_proposal: str | None = None

    def ask(self, result: T) -> Confirmation:
        text = render_result(result, RenderContext())
        if not text:
            raise RenderError(
                "The result rendered nothing to show the user; a confirmable "
                "result must show at least one public field."
            )
        confirmed = self._confirmed.get(self._key)
        if text == self._last_proposal or text == confirmed:
            # The step returned the draft unchanged. The user has already
            # seen it: closing is the PRD's "unchanged draft finishes".
            self._remember(text)
            return Yes()

        self._last_proposal = text
        # The proposal is the framework showing the result, not the assistant
        # speaking: it carries a marker so the transcript projects it as its own
        # kind, and a rendered question-shaped field label is not counted as
        # the assistant asking a question.
        self._messages.append(ModelResponse(parts=[TextPart(ProposalMessage(text=text).wire())]))
        self._io.display(f"\nAssistant: {text}")

        answer = self._io.confirm()
        self._messages.append(
            ModelRequest(parts=[UserPromptPart("Yes" if isinstance(answer, Yes) else f"No: {answer.reason}")])
        )

        if isinstance(answer, Yes):
            self._remember(text)
            return answer

        self._changes += 1
        if self._changes > self._max_changes:
            # The confirmation budget is spent; the last draft is the answer.
            self._remember(text)
            return Yes()

        self._messages.append(ModelRequest(parts=[FrameworkMessage(text=FrameworkMessage.CORRECTION).part()]))
        return answer

    def _remember(self, text: str) -> None:
        self._confirmed[self._key] = text


def confirmation_policy(
    *,
    io: ConfirmationIO,
    confirmed: dict[str, str],
    messages: list[ModelMessage],
    key: str,
) -> ConfirmationPolicy:
    """The confirmation part the atomic step owns for its own result."""
    return _ProposeAndConfirm(
        io=io,
        confirmed=confirmed,
        messages=messages,
        key=key,
    )
