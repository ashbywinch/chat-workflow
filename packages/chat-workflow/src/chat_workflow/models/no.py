"""The user rejects the draft and says why."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["No"]


class No(BaseModel):
    """The user rejects the draft and says why."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["no"] = "no"
    reason: str = Field(min_length=1, description="Why the draft is not right.")
