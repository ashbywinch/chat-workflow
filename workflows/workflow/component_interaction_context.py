# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentInteractionContext — how the assistant should work with the user."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.rendering import RenderContext

from .component_domain_spec import ComponentDomainSpec
from .component_structure import ComponentStructure


class ComponentInteractionContext(BaseModel):
    """What the assistant should prioritize, suggest, and watch for.

    This is preference data from the user. The questions are fixed by this
    schema, so the framework asks them; the model derives the picture from the
    answer, the renderer shows it, and a confirmation step settles it.
    """

    model_config = ConfigDict(title="how I should work with you")

    must_prioritize: Annotated[
        list[str],
        UserLabel(phrase="what I should always cover", aliases="must prioritize"),
    ] = Field(
        ...,
        description=(
            "What the assistant should always address during the conversation, "
            "e.g. 'Always ask about decisions early in the conversation'"
        ),
    )
    auto_suggest: Annotated[
        list[str],
        UserLabel(phrase="what I should suggest", aliases="auto suggest"),
    ] = Field(
        ...,
        description=(
            "What the assistant should suggest proactively to the user, "
            "e.g. 'Suggest action item owners based on the topic discussed'"
        ),
    )
    tone_preference: Annotated[
        str | None,
        UserLabel(phrase="how I should sound", aliases="tone preference"),
    ] = Field(
        default=None,
        description=(
            "Tone guidance for the assistant's communication style, "
            "e.g. 'Professional but friendly'. None means no preference."
        ),
    )
    user_pain_points: Annotated[
        list[str],
        UserLabel(phrase="what usually goes wrong", aliases="user pain points"),
    ] = Field(
        ...,
        description=("Common pitfalls the assistant should watch for, e.g. 'Users often forget to list attendees'"),
    )

    def render(self, context: RenderContext) -> str:
        """Say how the assistant proposes to work with the user."""
        lines: list[str] = []
        if self.must_prioritize:
            lines.append("Always cover: " + "; ".join(self.must_prioritize))
        if self.auto_suggest:
            lines.append("Suggest: " + "; ".join(self.auto_suggest))
        if self.tone_preference:
            lines.append(f"Tone: {self.tone_preference}")
        if self.user_pain_points:
            lines.append("Watch for: " + "; ".join(self.user_pain_points))
        return "\n".join(lines)

    @atomic_workflow_step
    @classmethod
    def gather(
        cls,
        domain_spec: Annotated[
            ComponentDomainSpec,
            (
                "The domain specification — what the artifact means in the user's"
                " world, its fields, and what makes it excellent"
            ),
        ],
        structure: Annotated[
            ComponentStructure,
            ("The structural design — what fields and rules the artifact follows"),
        ],
    ) -> ComponentInteractionContext:
        """Ask the three questions, then derive the interaction picture.

        Ask the user these three questions in one message:
        "When I help you create this, what should I always cover? What would
        you like me to suggest proactively? What usually goes wrong that I
        should catch?"

        Derive all four parts from their answer, using the domain spec and
        structure for the artifact. If the answer leaves one part empty,
        propose the usual answer for this kind of work. Do not ask the user to
        supply the parts; derive them. Leave the tone empty unless the user
        gave one. Return the complete context after their answer.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
