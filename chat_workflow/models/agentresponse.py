"""The three turn shapes the loop switches on."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .continueturn import Continue
from .failure import Failure
from .success import Success

__all__ = ["AgentResponse"]

type AgentResponse[TResult] = Annotated[Continue | Success[TResult] | Failure, Field(discriminator="intent")]
