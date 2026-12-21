"""JudgePayload."""

from __future__ import annotations

from pydantic import BaseModel


class JudgePayload(BaseModel):
    """The content and metadata the rule judge reads."""

    path: str
    media_type: str
    description: str
    content: str | None = None
