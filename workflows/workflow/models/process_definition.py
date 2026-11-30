# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
# lucidlint: ignore-file duplicate-module lucidlint#144: per-file mode pairs a one-class module's class with itself
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.conversation_rules import WARM_OPEN
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE, SELF_ONLY_ROLE

__all__ = ["ProcessDefinition"]


class ProcessDefinition(LLMValidated):
    """The steps of the user's work, who is involved, and who keeps it moving."""

    model_config = ConfigDict(title="your work and who does it")

    _validation_rules: ClassVar[list[str]] = [
        "Every step is a concrete action in the user's words, in the order the user does it.",
        "A step is not the name of the work as a whole; it is something the user does.",
        "The participants may name the user as 'You'. In this conversation "
        "that is the user's own role, not a placeholder, and it is valid "
        "alongside other named participants. A role the user does themselves "
        "is written '<role> (You)' — for example 'Expense Reporter (You)' — "
        "so it reads as the user, not a separate person. It is optional: a "
        "list of the other participants is complete without it.",
        "The person in charge is the person or role that keeps the work moving. The user's own role is valid when they do the work end "
        "to end; it is written '<role> (You)' (for example 'Freelance Writer "
        "(You)'), or 'You' when there is no role name. A job title the user "
        "states, such as 'Project Manager', is their own role and is "
        "accepted with the user marker. It is not "
        "the name of the work as a whole ('Meal Planning', 'Content Creation'), "
        "a label that is only generic ('Manager', 'Coordinator'), "
        "or a software product the user does not use. A role that names what "
        "it coordinates is specific ('Meeting Minutes Coordinator'), not "
        "generic. When the user names their own role as 'me', 'I', or "
        "'myself', that is their answer and is accepted; do not demand a job "
        "title. A separate coordinator is optional.",
    ]

    steps: Annotated[
        list[str],
        UserLabel(phrase="the steps", aliases="steps", guard=False),
    ] = Field(
        ...,
        description=(
            "The concrete steps of the work, in the order the user does them. "
            "A step is an action the user takes, not a phase or a component."
        ),
        min_length=1,
    )

    orchestrating_component: Annotated[
        str,
        UserLabel(
            phrase="who is in charge",
            aliases=("orchestrating component", "orchestrating"),
            guard=False,
        ),
    ] = Field(
        ...,
        description=(
            "The person or role that keeps the work moving. A role the user "
            "does themselves is written '<role> (You)', for example 'Expense "
            "Reporter (You)', or 'You' when there is no role name; the user "
            "marker is what makes it the user, not a separate person. The "
            "name of the work as a whole ('Meal Planning') is not a role. A "
            "bare 'Coordinator' is too generic; 'Meeting Minutes Coordinator' "
            "names what it coordinates and is specific enough."
        ),
        min_length=1,
    )
    participants: Annotated[
        list[str],
        UserLabel(phrase="everyone involved", aliases="participants", guard=False),
    ] = Field(
        ...,
        description=(
            "Everyone involved (people, roles, or systems). A role the user "
            "does themselves is written '<role> (You)', for example 'Expense "
            "Reporter (You)', or 'You' when there is no role name."
        ),
        min_length=1,
    )

    @atomic_workflow_step(
        conversation_validation_rules=[
            WARM_OPEN,
            NO_EXECUTOR_MODE,
            SELF_ONLY_ROLE,
        ],
    )
    @classmethod
    def generate_from_chat(
        cls,
        process_description: Annotated[
            str, "What the person already told you about how their work happens"
        ] = "",
    ) -> ProcessDefinition:
        """Gather the steps of the person's work, then return the complete definition in their words.

        The conversation has already opened. Ask what they do, and listen
        without structuring it. Use open-ended questions like "Anything else?"
        to make sure they have given the full list of steps before you finish.
        Propose the rest of the definition from what they said and ask them to
        confirm or correct it. Return the complete ProcessDefinition.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
