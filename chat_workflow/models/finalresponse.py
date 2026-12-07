"""The turn shapes for the last turn: no continue, so no question."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .failure import Failure
from .success import Success

__all__ = ["FinalResponse"]

type FinalResponse[TResult] = Annotated[Success[TResult] | Failure, Field(discriminator="intent")]
