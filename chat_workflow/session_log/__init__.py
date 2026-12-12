"""The session's transcript: one message log and the call tree over it.

A session records every step invocation as a call frame, so the log can be
read as a tree of calls rather than one undifferentiated conversation. An
atomic call also owns a message slice; a composite's own turns are the gaps
between the calls it made. A conversation made beside the session — the rule
judge — is a :class:`DetachedConversation`: its own message list, kept out of
the session's turns and rendered with the run's record.
"""

from __future__ import annotations

from .detachedconversation import DetachedConversation
from .sessionlog import SessionLog
from .stepcall import StepCall
from .transcriptsegment import TranscriptSegment

__all__ = ["DetachedConversation", "SessionLog", "StepCall", "TranscriptSegment"]
