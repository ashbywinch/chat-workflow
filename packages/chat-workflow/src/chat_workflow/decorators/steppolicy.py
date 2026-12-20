"""The decorator's policy for one workflow step: chat, rules and default texts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..workflow_step_config import WorkflowStepConfig

__all__ = ["StepPolicy"]


@dataclass(frozen=True)
class StepPolicy:
    """The decisions the decorator makes about how one step runs.

    The conversation shape (``chat`` and its retry), the author's rules, the
    deterministic result check and the default prompt texts. They belong
    together: each is a choice the decorator makes before any call.
    """

    chat: bool
    conversation_rules: dict[str, str]
    chat_on_retry: bool
    result_validator: Callable[[Any, dict[str, Any]], str | None] | None
    step_config: type[WorkflowStepConfig]
