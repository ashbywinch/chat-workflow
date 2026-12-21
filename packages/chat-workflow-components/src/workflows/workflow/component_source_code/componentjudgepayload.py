"""ComponentJudgePayload."""

from __future__ import annotations

from typing import TypedDict

__all__ = ["ComponentJudgePayload"]


class ComponentJudgePayload(TypedDict):
    """The module the judge reads, plus the conversation rules that apply to it.

    The generated code may declare its own conversation rules; the framework
    rules are not in the file, so they are carried here. Without them the judge
    cannot decide whether the conversation skill contradicts a rule that
    applies to it.
    """

    path: str
    media_type: str
    description: str
    content: str
    conversation_rules: list[str]
