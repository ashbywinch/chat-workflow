"""QuestionCountResult: the classifier's structured answer."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["QuestionCountResult"]


class QuestionCountResult(BaseModel):
    """The classifier's structured answer."""

    count: int = Field(ge=0, description="The number of distinct things the message asks the user to answer.")
