"""The only two answers to a confirmation: yes, or no with a reason."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .no import No
from .yes import Yes

__all__ = ["Confirmation"]

type Confirmation = Annotated[Yes | No, Field(discriminator="kind")]
