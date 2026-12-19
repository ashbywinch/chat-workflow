"""The one transcript a conversation reads from or writes to."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic_ai.messages import ModelMessage

__all__ = ["Transcript"]


class Transcript:
    """The one transcript a conversation reads from or writes to.

    A workflow step writes to the session's transcript and reads a visible
    projection of it; a standalone conversation owns its list, which the
    session's log records when the conversation is the rule judge. There is no
    second transcript.
    """

    def __init__(
        self,
        context: Sequence[ModelMessage],
        *,
        transcript: list[ModelMessage] | None = None,
        start: int = 0,
    ) -> None:
        self._context: list = list(context)
        self._target: list[ModelMessage] | None = transcript
        self._start: int = start
        self._own: list = list(context)

    @property
    def messages(self) -> list[ModelMessage]:
        """The request history: the visible context plus this step's turns."""
        if self._target is None:
            return self._own
        return [*self._context, *self._target[self._start :]]

    @messages.setter
    def messages(self, value: Sequence[ModelMessage]) -> None:
        if self._target is not None:
            raise AttributeError("A step's messages are the session transcript; it has no separate list to replace.")
        self._own: list = list(value)

    @property
    def target(self) -> list[ModelMessage]:
        """The transcript this conversation appends to."""
        return self._target if self._target is not None else self._own

    @property
    def start(self) -> int:
        """Where this step began in the transcript."""
        return self._start if self._target is not None else 0

    def append(self, messages: Sequence[ModelMessage]) -> None:
        self.target.extend(messages)
