"""get_logs_dir: the directory session logs are written to."""

from __future__ import annotations

from pathlib import Path

__all__ = ["get_logs_dir"]


def get_logs_dir(home: Path | None = None) -> Path:
    """Return the session log directory, creating it if it does not exist."""
    logs_dir = (home or Path.home()) / ".chat-workflow" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir
