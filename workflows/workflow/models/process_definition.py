# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
# lucidlint: ignore-file duplicate-module lucidlint#144: per-file mode pairs a one-class module's class with itself
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE, SELF_ONLY_ROLE

__all__ = ["ProcessDefinition"]


class ProcessDefinition(LLMValidated):
    """The steps of the user's work, who is involved, and who keeps it moving."""

    _validation_rules: ClassVar[list[str]] = [
        "Every step is a concrete action the user themselves performs, in the "
        "user's words and in the order they do it.",
        "A step is not the name of the work as a whole and not an action "
        "performed by another participant — for example a reviewer's technical "
        "review, an editor's line edit, or a handoff to someone else.",
        "The person in charge is the person or role that keeps the work "
        "moving. It is not the name of the work as a whole ('Meal Planning', "
        "'Content Creation'), a label that is only generic ('Manager', "
        "'Coordinator'), or the name of a software product or tool rather than "
        "a person or role. A role that names what it coordinates is specific "
        "('Meeting Minutes "
        "Coordinator'), not generic. When the user names their own role as "
        "'me', 'I', or 'myself', that is their answer and is accepted; do not "
        "demand a job title. A separate coordinator is optional.",
    ]

    steps: Annotated[
        list[str],
        UserLabel(phrase="the steps", aliases="steps", guard=False),
    ] = Field(
        ...,
        description=(
            "The concrete steps the user themselves performs, in order. A step "
            "is an action the user takes, not a component or an action "
            "performed by another participant."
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
            NO_EXECUTOR_MODE,
            SELF_ONLY_ROLE,
        ],
    )
    @classmethod
    def generate_from_chat(
        cls,
        process_description: Annotated[str, "What the person already told you about how their work happens"] = "",
    ) -> ProcessDefinition:
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
