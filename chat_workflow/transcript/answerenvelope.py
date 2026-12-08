"""AnswerEnvelope: the answer body a tool call carries."""

from __future__ import annotations

import json
from typing import Any, NamedTuple

from pydantic_ai.messages import TextPart, ToolCallPart

from ..models import AgentIntent

__all__ = ["AnswerEnvelope"]

# The output tools a step's conversation uses. A part may also carry
# ``tool_kind="output"``; older message histories predate that marker.
OUTPUT_TOOL_NAMES = frozenset({"continue", "success", "failure"})


def is_output_part(part: Any) -> bool:
    """True for a call or return belonging to one of the output tools."""
    return getattr(part, "tool_kind", None) == "output" or getattr(part, "tool_name", None) in OUTPUT_TOOL_NAMES


class AnswerEnvelope(NamedTuple):
    """The answer body a tool call carries."""

    intent: str | None = None
    message: str | None = None
    question: str | None = None

    @classmethod
    def from_tool_call(cls, part: ToolCallPart) -> AnswerEnvelope | None:
        """The envelope a tool call carries, or ``None`` when its body is not one."""
        args = part.args
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not isinstance(args, dict):
            return None
        body = args.get("response", args)
        if not isinstance(body, dict):
            return None
        intent = body.get("intent")
        if intent is None and part.tool_name in ("continue", "success", "failure"):
            intent = part.tool_name
        return cls(
            intent=intent,
            message=body.get("message"),
            question=body.get("question"),
        )

    @property
    def spoken(self) -> str | None:
        """The user-facing text of an answer: a continue's statement and question."""
        if self.is_continue:
            if self.message and self.question:
                return f"{self.message}\n\n{self.question}"
            return self.question or self.message
        return self.message

    @property
    def is_continue(self) -> bool:
        """Whether the answer asks for another turn."""
        return self.intent == AgentIntent.CONTINUE.value

    @property
    def is_final(self) -> bool:
        """Whether the answer ends the step: a success or a failure."""
        return self.intent in ("success", "failure")

    @property
    def question_text(self) -> str | None:
        """The assistant's continue turn as text, when it has one to say."""
        return self.spoken if self.is_continue and self.spoken else None

    @classmethod
    def is_raw_final(cls, text: str) -> bool:
        """Whether the text is the raw JSON of a success/failure answer.

        A provider sometimes returns the envelope as an escaped string inside
        ``response``, so both the plain and the escaped key forms count.
        """
        stripped = text.strip()
        if not stripped.startswith("{"):
            return False
        has_intent = '"intent"' in stripped or '\\"intent\\"' in stripped
        has_outcome = any(
            marker in stripped
            for marker in (
                '"success"',
                '"failure"',
                '\\"success\\"',
                '\\"failure\\"',
            )
        )
        return has_intent and has_outcome

    @classmethod
    def closes_conversation(cls, part: Any) -> bool:
        """Whether the part is a step's final answer: the answer call or its raw JSON."""
        if isinstance(part, ToolCallPart):
            if not is_output_part(part):
                return False
            envelope = cls.from_tool_call(part)
            return envelope is not None and envelope.is_final
        return isinstance(part, TextPart) and cls.is_raw_final(part.content)
