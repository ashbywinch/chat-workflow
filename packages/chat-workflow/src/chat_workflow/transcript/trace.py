"""Trace: one session's calls and turns, written into a shared list of lines."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic_ai.messages import ModelMessage

from .entries import entries
from .transcriptview import TranscriptView

__all__ = ["Trace"]


class Trace:
    """One session's calls and turns, written into a shared list of lines."""

    def __init__(self, session: Any, lines: list[str], *, root: bool) -> None:
        self._session: Any = session
        self._lines: list[str] = lines
        self._root: bool = root
        self._messages: Sequence[ModelMessage] = session.state.messages
        self._calls: Sequence[Any] = session.state.calls

    def append(self) -> None:
        if not self._root:
            self._lines.append("")
            self._lines.append(f"[session] {self._session.title or self._session.id}")
        cursor = 0
        for index, call in enumerate(self._calls):
            if call.depth != 0:
                continue
            if call.start > cursor:
                self._append_turns(self._messages[cursor : call.start], "caller")
            self._append_call(index)
            cursor = call.end
        if cursor < len(self._messages):
            self._append_turns(self._messages[cursor:], "caller")
        for child in self._session.children:
            Trace(child, self._lines, root=False).append()

    def _append_call(self, index: int) -> None:
        call = self._calls[index]
        name = call.step or "step"
        suffix = "" if call.chat else " (chat-off)"
        self._lines.append("")
        self._lines.append(f"[step] {name}{suffix}")
        self._lines.append(f"[step-input] {name}")
        self._lines.extend(Trace.indented_json(call.inputs or {}, ""))
        cursor = call.start
        for child_index in call.children:
            child = self._calls[child_index]
            if child.start > cursor:
                self._append_own(call, cursor, child.start, name)
            self._append_call(child_index)
            cursor = max(cursor, child.end)
        if cursor < call.end:
            self._append_own(call, cursor, call.end, name)
        self._lines.append("")
        self._lines.append(f"[step-output] {name}")
        if call.output is None:
            self._lines.append("(none)")
        else:
            self._lines.extend(Trace.indented_json(call.output, ""))
        self._lines.append(f"[end] {name}")

    def _append_own(self, call: Any, start: int, end: int, label: str) -> None:
        """A call's own turns: a chat step's conversation, or a composite's lines.

        A chat-off atomic step's own turns are internal protocol, not something
        a person saw. A composite has no conversation, but the lines it says
        with ``say``/``prompt`` are user-visible turns of the conversation.
        """
        if not (call.chat or call.composite):
            return
        self._append_turns(self._messages[start:end], label)

    def _append_turns(self, messages: Sequence[ModelMessage], label: str) -> None:
        for entry in entries(messages, view=TranscriptView.DELIVERED):
            self._lines.append(f"[{entry.kind}] {label}")
            self._lines.extend(entry.text.splitlines())

    @staticmethod
    def indented_json(value: Any, indent: str) -> list[str]:
        """The value as JSON, every line carrying the indent."""
        text = json.dumps(Trace._jsonable(value), indent=2, default=str)
        return [f"{indent}{line}" for line in text.splitlines()]

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(key): Trace._jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Trace._jsonable(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return repr(value)
