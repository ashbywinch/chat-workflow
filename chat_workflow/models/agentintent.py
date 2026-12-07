"""What the agent wants the framework to do next."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["AgentIntent"]


class AgentIntent(StrEnum):
    """What the agent wants the framework to do next."""

    CONTINUE = "continue"
    SUCCESS = "success"
    FAILURE = "failure"
