"""log_session: write one session's transcript and outcome as JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from ..transcript import dump
from .logsdir import get_logs_dir
from .sessionrecord import SessionRecord
from .storedsession import StoredSession
from .userfeedback import UserFeedback

__all__ = ["log_session"]


def log_session(record: SessionRecord, *, logs_dir: Path | None = None) -> Path:
    """Write one session's transcript and outcome as JSON.

    ``messages`` is the transcript itself (PydanticAI's message list), stored
    in its own serialised form: a second, text-only message shape would lose
    thinking, tool traffic and retry prompts.
    """
    directory = logs_dir or get_logs_dir()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = directory / f"session_{timestamp}.json"

    stored = StoredSession(
        timestamp=datetime.now().isoformat(),
        model=record.model,
        turn_count=record.turn_count,
        context=record.context,
        messages=json.loads(dump(record.messages)),
        criteria=record.criteria,
        user_feedback=UserFeedback(
            success_judgement=record.success_judgement,
            feedback_text=record.feedback_text,
        ),
    )

    log_path.write_text(json.dumps(asdict(stored), indent=2))
    return log_path
