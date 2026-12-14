"""entries: the transcript as (kind, text), in the order the model saw it."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from ..models import FrameworkMessage, ProposalMessage
from .answerenvelope import AnswerEnvelope, is_output_part
from .parttext import part_text
from .prompts import CORRECTION_PROMPTS
from .transcriptentry import TranscriptEntry
from .transcriptview import TranscriptView

__all__ = ["entries"]


def entries(
    messages: Sequence[ModelMessage],
    *,
    view: TranscriptView = TranscriptView.AUDIT,
) -> list[TranscriptEntry]:
    """The transcript as ``(kind, text)``, in the order the model saw it.

    ``DELIVERED`` drops a response the framework or a validator refused, and
    keeps only the turns a person saw. ``AUDIT`` keeps every attempt and every
    framework turn, for debugging.
    """
    suppressed: set[int] = set()
    if view is TranscriptView.DELIVERED:
        last_response: int | None = None
        for index, message in enumerate(messages):
            if isinstance(message, ModelResponse):
                last_response = index
            elif isinstance(message, ModelRequest) and last_response is not None and _has_correction_prompt(message):
                suppressed.add(last_response)
    last_answer = _last_answer_index(messages)
    result: list[TranscriptEntry] = []
    for index, message in enumerate(messages):
        if index in suppressed:
            continue
        if isinstance(message, ModelRequest):
            result.extend(_request_entries(message))
        elif isinstance(message, ModelResponse):
            result.extend(_response_entries(message, is_answer=index == last_answer))
    if view is TranscriptView.DELIVERED:
        result = TranscriptEntry.delivered(result)
    # An output retry can leave the same assistant text twice in a row: the
    # rejected attempt and the accepted one. A person saw it once, so the
    # transcript shows it once.
    return TranscriptEntry.without_repeats(result)


def _has_correction_prompt(message: ModelRequest) -> bool:
    """True when this request rejects the response before it.

    Three kinds of rejection exist: the framework's correction prompt, an
    output validator's retry feedback, and a retried ``answer`` tool return.
    All three mean the previous response was never delivered.
    """
    return any(
        isinstance(part, RetryFeedbackPart)
        or (
            isinstance(part, ToolReturnPart)
            and is_output_part(part)
            and getattr(part, "outcome", "success") == "retried"
        )
        or (isinstance(part, UserPromptPart) and part_text(part.content).strip() in CORRECTION_PROMPTS)
        for part in message.parts
    )


def _last_answer_index(messages: Sequence[ModelMessage]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelResponse) and any(
            AnswerEnvelope.closes_conversation(part) for part in message.parts
        ):
            return index
    return None


def _request_entries(message: ModelRequest) -> Iterable[TranscriptEntry]:
    for part in message.parts:
        if isinstance(part, SystemPromptPart):
            framework = FrameworkMessage.parse(part_text(part.content))
            if framework is not None:
                yield TranscriptEntry(kind="framework", text=framework.text)
            # Otherwise these are the agent's instructions: the step's own
            # record of them is the prompt, not a transcript entry.
            continue
        if isinstance(part, UserPromptPart):
            text = part_text(part.content)
            framework = FrameworkMessage.parse(text)
            if framework is not None:
                yield TranscriptEntry(kind="framework", text=framework.text)
            else:
                yield TranscriptEntry(kind="user", text=text)
        elif isinstance(part, RetryFeedbackPart):
            yield TranscriptEntry(kind="validation", text=part_text(part.content))
        elif isinstance(part, ToolReturnPart):
            outcome = getattr(part, "outcome", "success")
            if is_output_part(part) and outcome != "retried":
                # the accepted answer, already shown as its call; a retried
                # answer's tool result is the rejection the model answered
                continue
            kind = "validation" if outcome == "retried" else "tool-return"
            content = part.content
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            yield TranscriptEntry(kind=kind, text=text)


def _response_entries(message: ModelResponse, *, is_answer: bool) -> Iterable[TranscriptEntry]:
    for part in message.parts:
        if isinstance(part, TextPart):
            proposal = ProposalMessage.parse(part.content)
            if proposal is not None:
                yield TranscriptEntry(kind="proposal", text=proposal.text)
            elif part.content.strip():
                # A rejected attempt's envelope is as internal as the accepted
                # one: no user ever saw either.
                kind = "output" if AnswerEnvelope.is_raw_final(part.content) or is_answer else "assistant"
                yield TranscriptEntry(kind=kind, text=part.content)
        elif isinstance(part, ThinkingPart):
            yield TranscriptEntry(kind="thinking", text=part.content)
        elif isinstance(part, ToolCallPart):
            if is_output_part(part):
                envelope = AnswerEnvelope.from_tool_call(part)
                spoken = envelope.spoken if envelope is not None else None
                # A continue answer is the assistant's question and is shown;
                # a success/failure answer is the structured result and is not.
                kind = "output" if envelope is not None and envelope.is_final else "assistant"
                yield TranscriptEntry(kind=kind, text=spoken or part.args_as_json_str())
            else:
                yield TranscriptEntry(kind="tool-call", text=f"{part.tool_name}({part.args_as_json_str()})")
