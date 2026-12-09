"""One exchange with the model, validated to its output type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage

from .resend import Resend

__all__ = ["ModelTurn"]

T = TypeVar("T")


@dataclass(frozen=True)
class ModelTurn(Generic[T]):
    """One exchange with the model, validated to *T*.

    ``messages`` are the messages this run produced (the prompt, the model's
    responses, every tool call and return, every retry prompt). The
    conversation appends them to its history; a caller that stores a transcript
    stores these, not a rendering of them.
    """

    output: T
    messages: list[ModelMessage]
    usage: RunUsage
    resends: tuple[Resend, ...] = ()
