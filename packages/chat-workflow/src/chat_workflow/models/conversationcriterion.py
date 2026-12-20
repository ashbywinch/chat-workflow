"""One conversation criterion: a label and a pass/fail condition."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ConversationCriterion"]


class ConversationCriterion(BaseModel):
    """One condition the judge marks pass or fail from the transcript.

    The description is a statement about the conversation — "The assistant
    explains what the step is doing" — not an instruction to the agent. Whether
    a description is decidable from a transcript is a judgment, not a
    deterministic check; instructions are the step's docstring and
    ``WorkflowStepConfig``.
    """

    model_config = ConfigDict(frozen=True)

    label: str = Field(min_length=1, description="The criterion's name, shown in the verdict.")
    description: str = Field(min_length=1, description="The pass/fail condition the judge applies.")
