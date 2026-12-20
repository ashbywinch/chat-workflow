"""The user accepts the draft."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = ["Yes"]


class Yes(BaseModel):
    """The user accepts the draft."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["yes"] = "yes"
