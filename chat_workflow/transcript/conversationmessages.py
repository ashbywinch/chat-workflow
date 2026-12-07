"""conversation_messages: the user-visible conversation, projected to messages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)

from ..models import AgentAnswer, FrameworkMessage
from ..session_log import TranscriptSegment
from .answerenvelope import AnswerEnvelope
from .parttext import part_text
from .prompts import INTERNAL_PROMPTS

__all__ = ["conversation_messages"]


def conversation_messages(
    messages: Sequence[ModelMessage],
    *,
    segments: Sequence[TranscriptSegment] | None = None,
    level_only: bool = False,
) -> list[ModelMessage]:
    """Project a session log to the user-visible conversation as messages.

    The log holds every step's raw traffic: system prompts, tool calls, tool
    returns, thinking and validation corrections. A later chat-on step should
    see the conversation a person had — user text, assistant text, and the
    assistant's continue questions — not the previous step's protocol. The
    previous step's result reaches it as an input parameter, not as an old
    tool call under a different schema.

    With ``level_only`` and the session's segments, the projection keeps only
    the conversation at this session's level: the gaps between step segments.
    A nested step's own conversation is not replayed into its siblings; its
    result reaches them as a parameter. This is the context a composite passes
    on: its own turns and its children's outputs, not the children's turns.
    """
    if level_only and segments:
        visible: list[ModelMessage] = []
        cursor = 0
        for segment in segments:
            if segment.start > cursor:
                visible.extend(_visible_slice(messages[cursor : segment.start]))
            cursor = segment.end
        if cursor < len(messages):
            visible.extend(_visible_slice(messages[cursor:]))
        return visible
    return _visible_slice(messages)


def _visible_slice(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    visible: list[ModelMessage] = []
    for message in messages:
        projected = _visible_message(message)
        if projected is not None:
            visible.append(projected)
    return visible


def _visible_message(message: ModelMessage) -> ModelMessage | None:
    if isinstance(message, ModelRequest):
        parts = [
            part
            for part in message.parts
            if (
                isinstance(part, UserPromptPart)
                and part_text(part.content).strip() not in INTERNAL_PROMPTS
                and FrameworkMessage.parse(part_text(part.content)) is None
            )
            or (isinstance(part, SystemPromptPart) and FrameworkMessage.parse(part_text(part.content)) is not None)
        ]
        return ModelRequest(parts=parts) if parts else None
    if not isinstance(message, ModelResponse):
        return None
    parts = _visible_response_parts(message)
    return ModelResponse(parts=parts) if parts else None


def _visible_response_parts(message: ModelResponse) -> list[Any]:
    parts: list[Any] = []
    for part in message.parts:
        if isinstance(part, TextPart):
            if part.content.strip():
                parts.append(part)
        elif isinstance(part, ToolCallPart) and part.tool_name == AgentAnswer.TOOL_NAME:
            envelope = AnswerEnvelope.from_tool_call(part)
            text = envelope.question_text if envelope is not None else None
            if text:
                parts.append(TextPart(text))
    return parts
