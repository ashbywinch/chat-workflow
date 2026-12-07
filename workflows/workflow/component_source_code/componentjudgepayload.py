"""ComponentJudgePayload."""

from __future__ import annotations

from typing import TypedDict

__all__ = ["ComponentJudgePayload"]


class ComponentJudgePayload(TypedDict):
    """The module the judge reads, plus the checklist its steps are held to.

    The generated code may declare its own conversation rules; the framework
    default is not in the file, so it is carried here. Without it the judge
    cannot decide whether a brief contradicts a rule that applies to it.
    """

    path: str
    media_type: str
    description: str
    content: str
    default_conversation_rules: list[str]
