"""What the model was told and what it said, read from the stored messages.

The transcript *is* PydanticAI's message list: thinking, tool calls, tool
returns, retry prompts and the final structured output all live there, and
``ModelMessagesTypeAdapter`` round-trips it byte-for-byte. This package is the
one projection of that list into text — for the debug stream, for a failure
message, and for a judge — plus the serialisation used by anything that stores
a run.

Two views, one source. ``TranscriptView.DELIVERED`` is the conversation a
person saw and a judge grades: the user's turns and the assistant's delivered
replies, with no rejected attempts, retry prompts, thinking or tool traffic.
``TranscriptView.AUDIT`` is the whole record for debugging: every attempt,
including the rejected outputs and the retry prompt that answered them.
Nothing is inferred from message text, and no second history exists.
``render_detached`` adds a conversation made beside the session — the rule
judge — from its own list; it is audit evidence, never a user turn.
"""

from __future__ import annotations

from .answerenvelope import AnswerEnvelope
from .conversationmessages import conversation_messages
from .dump import dump
from .entries import entries
from .load import load
from .recordview import StoredDetachedConversation, render_record
from .render import render
from .rendercalltrace import render_call_trace
from .renderdetached import render_detached
from .rendersessiontree import render_session_tree
from .trace import Trace as Trace
from .transcriptentry import TranscriptEntry
from .transcriptview import TranscriptView

__all__ = [
    "AnswerEnvelope",
    "StoredDetachedConversation",
    "TranscriptEntry",
    "TranscriptView",
    "conversation_messages",
    "dump",
    "entries",
    "load",
    "render",
    "render_call_trace",
    "render_detached",
    "render_record",
    "render_session_tree",
]
