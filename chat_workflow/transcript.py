"""What the model was told and what it said, read from the stored messages.

The transcript *is* PydanticAI's message list: thinking, tool calls, tool
returns, retry prompts and the final structured output all live there, and
``ModelMessagesTypeAdapter`` round-trips it byte-for-byte. This module is the
one projection of that list into text — for the debug stream, for a failure
message, and for a judge — plus the serialisation used by anything that stores
a run.

Two views, one source. ``TranscriptView.DELIVERED`` is the conversation a
person saw and a judge grades: the user's turns and the assistant's delivered
replies, with no rejected attempts, retry prompts, thinking or tool traffic.
``TranscriptView.AUDIT`` is the whole record for debugging: every attempt,
including the rejected outputs and the retry prompt that answered them.
Nothing is inferred from message text, and no second history exists.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Any, NamedTuple

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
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

from .models import AgentAnswer, AgentIntent, FrameworkMessage
from .session_log import TranscriptSegment

__all__ = [
    "AnswerEnvelope",
    "TranscriptEntry",
    "TranscriptView",
    "conversation_messages",
    "dump",
    "entries",
    "load",
    "render",
    "render_call_trace",
    "render_session_tree",
]


class TranscriptView(StrEnum):
    """Which record a reader gets.

    ``DELIVERED`` is the conversation a person saw and a judge grades: the
    user's turns and the assistant's delivered replies. ``AUDIT`` is the whole
    record for debugging: every attempt, the rejection that answered it, the
    framework prompts, thinking and tool traffic.
    """

    DELIVERED = "delivered"
    AUDIT = "audit"


class TranscriptEntry(NamedTuple):
    """One line of the transcript: what kind of turn, and its text."""

    kind: str
    text: str


class AnswerEnvelope(NamedTuple):
    """The answer body a tool call carries."""

    intent: str | None = None
    message: str | None = None
    question: str | None = None


# Entry kinds. ``output`` is the final structured response (the request's
# schema made it, the caller validated it); ``structured-result`` is the typed
# value the workflow produced.
_USER_KINDS = frozenset({"user", "assistant"})

# The framework speaks first and last for a step that has no user of its own.
# These prompts reach the model as user turns, but a person never said them, so
# the user view does not show them and a judge is not asked to read them.
_FRAMEWORK_PROMPTS = frozenset(
    {
        "Start the conversation.",
    }
)


# The prompts the framework injects after a turn it corrects: a failure that
# gets one more turn. The corrected turn was never delivered to the user, so
# the user view drops it.
_CORRECTION_PROMPTS = frozenset(
    {
        "You returned failure. Continue with what you were given: propose the "
        "result, or ask the one question you still need. Failure is only for a "
        "user who refuses to engage or input that cannot be interpreted.",
    }
)


_INTERNAL_PROMPTS = _FRAMEWORK_PROMPTS | _CORRECTION_PROMPTS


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
            and part.tool_name == AgentAnswer.TOOL_NAME
            and getattr(part, "outcome", "success") == "retried"
        )
        or (isinstance(part, UserPromptPart) and _text(part.content).strip() in _CORRECTION_PROMPTS)
        for part in message.parts
    )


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
        result = _delivered_entries(result)
    # An output retry can leave the same assistant text twice in a row: the
    # rejected attempt and the accepted one. A person saw it once, so the
    # transcript shows it once.
    deduped: list[TranscriptEntry] = []
    _dedupe_assistant_repeats(deduped, result)
    return deduped


def _delivered_entries(result: Sequence[TranscriptEntry]) -> list[TranscriptEntry]:
    """Only the user and assistant turns a person saw."""
    return [
        entry
        for entry in result
        if entry.kind in _USER_KINDS
        and not (entry.kind == "user" and entry.text.strip() in _INTERNAL_PROMPTS)
    ]


def _dedupe_assistant_repeats(deduped, result):
    for kind, text in result:
        if deduped and kind == "assistant" and deduped[-1][0] == "assistant" and deduped[-1][1].strip() == text.strip():
            continue
        deduped.append(TranscriptEntry(kind=kind, text=text))


def render(
    messages: Sequence[ModelMessage],
    *,
    view: TranscriptView = TranscriptView.AUDIT,
    result: Any = None,
    segments: Sequence[TranscriptSegment] | None = None,
) -> str:
    """The transcript as text, in the delivered or audit view.

    ``result`` is the validated value the workflow produced. With it, the raw
    structured answer is not repeated as a turn; the result takes its place.
    Without it (a failed run), the audit view keeps the raw answer as evidence
    of what went wrong.

    ``segments`` marks each step's slice of the concatenated transcript. The
    delivered view needs it: a session log holds several steps, each with its
    own final answer, and only the step's own answer may be dropped as
    internal. A chat-off step's turns are dropped entirely — no user saw them.
    """
    if view is TranscriptView.DELIVERED and segments:
        parts = _user_segment_entries(messages, segments)
    else:
        parts = _conversation_entries(messages, view, result)
    if result is not None:
        parts.append(_structured_result_entry(result, view))
    return "\n---\n".join(f"[{kind}]\n{text}" for kind, text in parts)


def render_session_tree(
    session: Any,
    *,
    view: TranscriptView = TranscriptView.AUDIT,
) -> str:
    """Render a session and its children, each with its own final result.

    This is the generic transcript of a session tree: the CLI can export it,
    an eval can record it, and a nested run reads as the calls it made. Each
    session contributes its own conversation and its own result; a child's
    result is never rendered against the parent's conversation.
    """
    parts: list[str] = []
    for item in session.walk():
        text = render(
            item.state.messages,
            view=view,
            result=item.state.final_result,
            segments=item.state.segments,
        )
        if text:
            parts.append(text)
    return "\n---\n".join(parts)


def _user_segment_entries(
    messages: Sequence[ModelMessage],
    segments: Sequence[TranscriptSegment],
) -> list[TranscriptEntry]:
    # Steps cover slices of the log; the composite's own turns (echoes and
    # spoken messages) sit in the gaps between them and must stay: they are
    # exactly what the user saw happen between steps.
    ranges: list[tuple[int, int, bool]] = []
    cursor = 0
    for segment in segments:
        if segment.start > cursor:
            ranges.append((cursor, segment.start, True))
        ranges.append((segment.start, segment.end, segment.chat))
        cursor = segment.end
    if cursor < len(messages):
        ranges.append((cursor, len(messages), True))
    parts: list[TranscriptEntry] = []
    for start, end, chat in ranges:
        if not chat:
            continue
        for kind, text in entries(messages[start:end], view=TranscriptView.DELIVERED):
            if kind in {"output", "framework"}:
                continue
            if kind == "user" and text.strip() in _INTERNAL_PROMPTS:
                continue
            parts.append(TranscriptEntry(kind=kind, text=text))
    return parts


def _conversation_entries(
    messages: Sequence[ModelMessage],
    view: TranscriptView,
    result: Any,
) -> list[TranscriptEntry]:
    parts: list[TranscriptEntry] = []
    for kind, text in entries(messages, view=view):
        if kind == "output":
            # In the audit view a failed run keeps its last answer as
            # evidence. A judge never sees it: the raw envelope is internal.
            if view is TranscriptView.AUDIT and result is None:
                parts.append(TranscriptEntry(kind=kind, text=text))
            continue
        if view is TranscriptView.DELIVERED and kind not in _USER_KINDS:
            continue
        if view is TranscriptView.DELIVERED and kind == "user" and text.strip() in _INTERNAL_PROMPTS:
            continue
        parts.append(TranscriptEntry(kind=kind, text=text))
    return parts


def _structured_result_entry(result: Any, view: TranscriptView) -> TranscriptEntry:
    if view is TranscriptView.DELIVERED:
        return TranscriptEntry(
            kind="structured-result",
            text="(the workflow produced its validated result)",
        )
    rendered = (
        result.model_dump_json(indent=2)
        if hasattr(result, "model_dump_json")
        else json.dumps(result, indent=2, default=str)
    )
    return TranscriptEntry(kind="structured-result", text=rendered)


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
                and _text(part.content).strip() not in _INTERNAL_PROMPTS
                and FrameworkMessage.parse(_text(part.content)) is None
            )
            or (isinstance(part, SystemPromptPart) and FrameworkMessage.parse(_text(part.content)) is not None)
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
            envelope = _answer_envelope(part)
            text = _envelope_text(envelope)
            if text and envelope is not None and envelope.intent == AgentIntent.CONTINUE.value:
                parts.append(TextPart(text))
    return parts


def render_call_trace(
    session: Any,
    *,
    result: Any = None,
    title: str | None = None,
) -> str:
    """Render a session tree as the call trace a judge reads.

    Every block is ``[origin] label`` followed by its content, separated by
    blank lines. The origin says who produced the text: ``user``/``assistant``
    are conversational turns; ``step-input``/``step-output``/``result`` are
    typed values, never turns. A child session carries its own label, so a
    longer run reads as calls in and out rather than one undifferentiated
    conversation.
    """
    lines: list[str] = []
    if title:
        lines.append(f"[trace] {title}")
    _Trace(session, lines, root=True).append()
    if result is not None:
        lines.append("")
        lines.append(f"[result] {title or 'result'}")
        lines.extend(_indented_json(result, ""))
    return "\n".join(lines)


class _Trace:
    """One session's calls and turns, written into a shared list of lines."""

    def __init__(self, session: Any, lines: list[str], *, root: bool) -> None:
        self._session = session
        self._lines = lines
        self._root = root
        self._messages: Sequence[ModelMessage] = session.state.messages
        self._calls: Sequence[Any] = session.state.calls

    def append(self) -> None:
        if not self._root:
            self._lines.append("")
            self._lines.append(f"[session] {self._session.title or self._session.id}")
        cursor = 0
        for index, call in enumerate(self._calls):  # lucidlint: ignore loop-pipeline ordered writes
            if call.depth != 0:
                continue
            if call.start > cursor:
                self._append_turns(self._messages[cursor : call.start], "caller")
            self._append_call(index)
            cursor = call.end
        if cursor < len(self._messages):
            self._append_turns(self._messages[cursor:], "caller")
        for child in self._session.children:  # lucidlint: ignore loop-pipeline renders each child in order
            _Trace(child, self._lines, root=False).append()

    def _append_call(self, index: int) -> None:
        call = self._calls[index]
        name = call.step or "step"
        suffix = "" if call.chat else " (chat-off)"
        self._lines.append("")
        self._lines.append(f"[step] {name}{suffix}")
        self._lines.append(f"[step-input] {name}")
        self._lines.extend(_indented_json(call.inputs or {}, ""))
        if call.chat:
            self._append_turns(self._own_messages(call), name)
        for child_index in call.children:
            self._append_call(child_index)
        self._lines.append("")
        self._lines.append(f"[step-output] {name}")
        if call.output is None:
            self._lines.append("(none)")
        else:
            self._lines.extend(_indented_json(call.output, ""))
        self._lines.append(f"[end] {name}")

    def _own_messages(self, call: Any) -> list[ModelMessage]:
        """The messages a call owns: its span minus the spans of its direct calls."""
        owned: list[ModelMessage] = []
        cursor = call.start
        for child_index in call.children:
            child = self._calls[child_index]
            if child.start > cursor:
                owned.extend(self._messages[cursor : child.start])
            cursor = max(cursor, child.end)
        if cursor < call.end:
            owned.extend(self._messages[cursor : call.end])
        return owned

    def _append_turns(self, messages: Sequence[ModelMessage], label: str) -> None:
        for kind, text in entries(messages, view=TranscriptView.DELIVERED):
            if kind not in _USER_KINDS:
                continue
            if kind == "user" and text.strip() in _INTERNAL_PROMPTS:
                continue
            self._lines.append(f"[{kind}] {label}")
            self._lines.extend(text.splitlines())



def _indented_json(value: Any, indent: str) -> list[str]:
    text = json.dumps(_jsonable(value), indent=2, default=str)
    return [f"{indent}{line}" for line in text.splitlines()]


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def dump(messages: Sequence[ModelMessage]) -> bytes:
    """The stored form: the message list, byte-for-byte."""
    return ModelMessagesTypeAdapter.dump_json(list(messages))


def load(data: bytes | str) -> list[ModelMessage]:
    """Read a transcript written by :func:`dump`."""
    return ModelMessagesTypeAdapter.validate_json(data)


def _answer_envelope(part: ToolCallPart) -> AnswerEnvelope | None:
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
    return AnswerEnvelope(
        intent=body.get("intent"),
        message=body.get("message"),
        question=body.get("question"),
    )


def _envelope_text(envelope: AnswerEnvelope | None) -> str | None:
    """The user-facing text of an answer: a continue's statement and question."""
    if envelope is None:
        return None
    if envelope.intent == AgentIntent.CONTINUE.value:
        if envelope.message and envelope.question:
            return f"{envelope.message}\n\n{envelope.question}"
        return envelope.question or envelope.message
    return envelope.message


def _is_final_answer(envelope: AnswerEnvelope | None) -> bool:
    return envelope is not None and envelope.intent in ("success", "failure")


def _text_is_an_envelope(text: str) -> bool:
    """True for the raw JSON of a success/failure answer, however it arrived.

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


def _last_answer_index(messages: Sequence[ModelMessage]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, ModelResponse):
            continue
        for part in message.parts:
            if (
                isinstance(part, ToolCallPart)
                and part.tool_name == AgentAnswer.TOOL_NAME
                and _is_final_answer(_answer_envelope(part))
            ):
                return index
            if isinstance(part, TextPart) and _text_is_an_envelope(part.content):
                return index
    return None


def _request_entries(message: ModelRequest) -> Iterable[TranscriptEntry]:
    for part in message.parts:
        if isinstance(part, SystemPromptPart):
            framework = FrameworkMessage.parse(_text(part.content))
            if framework is not None:
                yield TranscriptEntry(kind="framework", text=framework.text)
            # Otherwise these are the agent's instructions: the step's own
            # record of them is the prompt, not a transcript entry.
            continue
        if isinstance(part, UserPromptPart):
            text = _text(part.content)
            framework = FrameworkMessage.parse(text)
            if framework is not None:
                yield TranscriptEntry(kind="framework", text=framework.text)
            else:
                yield TranscriptEntry(kind="user", text=text)
        elif isinstance(part, RetryFeedbackPart):
            yield TranscriptEntry(kind="validation", text=_text(part.content))
        elif isinstance(part, ToolReturnPart):
            outcome = getattr(part, "outcome", "success")
            if part.tool_name == AgentAnswer.TOOL_NAME and outcome != "retried":
                # the accepted answer, already shown as its call; a retried
                # answer's tool result is the rejection the model answered
                continue
            kind = "validation" if outcome == "retried" else "tool-return"
            yield TranscriptEntry(kind=kind, text=_tool_return_text(part))


def _response_entries(message: ModelResponse, *, is_answer: bool) -> Iterable[TranscriptEntry]:
    for part in message.parts:
        if isinstance(part, TextPart):
            if part.content.strip():
                # A rejected attempt's envelope is as internal as the accepted
                # one: no user ever saw either.
                kind = "output" if _text_is_an_envelope(part.content) or is_answer else "assistant"
                yield TranscriptEntry(kind=kind, text=part.content)
        elif isinstance(part, ThinkingPart):
            yield TranscriptEntry(kind="thinking", text=part.content)
        elif isinstance(part, ToolCallPart):
            if part.tool_name == AgentAnswer.TOOL_NAME:
                envelope = _answer_envelope(part)
                spoken = _envelope_text(envelope)
                # A continue answer is the assistant's question and is shown;
                # a success/failure answer is the structured result and is not.
                kind = "output" if _is_final_answer(envelope) else "assistant"
                yield TranscriptEntry(kind=kind, text=spoken or part.args_as_json_str())
            else:
                yield TranscriptEntry(kind="tool-call", text=f"{part.tool_name}({part.args_as_json_str()})")


def _tool_return_text(part: ToolReturnPart) -> str:
    content = part.content
    return content if isinstance(content, str) else json.dumps(content, default=str)


def _text(content: Any) -> str:
    """A user or feedback part's text, even when it carries rich content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(item if isinstance(item, str) else str(item) for item in content)
    return str(content)
