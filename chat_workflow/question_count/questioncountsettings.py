"""QuestionCountSettings: which model counts asks, and how to reach it."""

from __future__ import annotations

from dataclasses import dataclass

from ..providercatalog import ProviderType

__all__ = ["QuestionCountSettings"]


@dataclass(frozen=True)
class QuestionCountSettings:
    """Which model counts the asks, and how to reach it."""

    provider: ProviderType = "openai"
    model: str = "openai/dynamic/fallback2"
    api_key_env: str | None = None
    api_base: str | None = None
    # One short completion; twenty seconds covers a slow gateway under load
    # while still keeping a classifier outage from stalling the conversation.
    timeout: float = 20.0
