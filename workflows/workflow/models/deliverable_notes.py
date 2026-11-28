"""What the user said about the thing they make."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["DeliverableNotes"]

class DeliverableNotes(BaseModel):
    """What the user said about the thing they make, in their own words."""

    notes: str = Field(
        min_length=1,
        description=(
            "The user's description of the thing they make, in their own "
            "words: what they call it, who it is for, what it contains, and "
            "what happens to it. Not your reply to them."
        ),
    )
