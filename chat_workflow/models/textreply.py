"""One piece of user-facing text, such as a greeting or a closing."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["TextReply"]


class TextReply(BaseModel):
    """One piece of user-facing text, such as a greeting or a closing."""

    text: str = Field(
        min_length=1,
        description="The text to show the user.",
    )
