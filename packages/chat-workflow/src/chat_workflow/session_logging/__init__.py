"""Session logging: one session's transcript and outcome, ready to store.

A session record is the caller's summary of a run; ``log_session`` writes it
to disk as JSON, with PydanticAI's message list serialised in its own form.
"""

from __future__ import annotations

from .logsdir import get_logs_dir
from .logsession import log_session
from .sessionrecord import SessionRecord
from .storedsession import StoredSession as StoredSession
from .userfeedback import UserFeedback as UserFeedback

__all__ = ["SessionRecord", "get_logs_dir", "log_session"]
