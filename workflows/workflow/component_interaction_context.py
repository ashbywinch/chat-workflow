# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentInteractionContext — how the assistant should work with the user."""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.rendering import Renderable

from .component_domain_spec import ComponentDomainSpec
from .component_structure import ComponentStructure


class ComponentInteractionContext(Renderable):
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

        You gather how the user wants to be helped, not how their work runs.
        The user may describe their process or a problem with it. Do not
        discuss it and do not propose a solution: this conversation is only
        about the assistant's behaviour when it helps them create the artifact.

        Ask these three questions in one message:
        "When I help you create this, what should I always cover? What would
        you like me to suggest proactively? What usually goes wrong that I
        should catch?"

        Derive all four parts from their answer, using the domain spec and
        structure for the artifact. If the answer leaves one part empty,
        propose the usual answer for this kind of work. Do not ask the user to
        supply the parts; derive them. Leave the tone empty unless the user
        gave one. Then show the four parts as a short list and ask the user to
        confirm or adjust. Finish when they confirm or correct, and return the
        complete context.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
