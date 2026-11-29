# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
from __future__ import annotations

from typing import Annotated, ClassVar, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.conversation_rules import WARM_OPEN
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import RenderContext

from ..conversation_rules import GAP_ONE_POSSIBILITY, NO_EXECUTOR_MODE, SELF_ONLY_ROLE


class ProcessStage(BaseModel):
    """One broad stage of the work, with the concrete steps inside it."""

    name: Annotated[str, UserLabel(phrase="the stage", aliases="stage")] = Field(
        ...,
        description=(
            "A broad stage of the work, named as the user names it (for "
            "example 'Plan', 'Shop', 'Cook')."
        ),
        min_length=1,
    )
    steps: Annotated[list[str], UserLabel(phrase="the steps", aliases="steps")] = Field(
        ...,
        description=(
            "The concrete steps inside this stage, in the user's words (for "
            "example 'check the fridge', 'write a list'). A step is not the "
            "stage's name repeated."
        ),
        min_length=1,
    )


class ProcessDefinition(LLMValidated):
    """The stages of the user's work, each with its concrete steps."""

    model_config = ConfigDict(title="the stages of your work")

    _validation_rules: ClassVar[list[str]] = [
        "The stages are broad; each stage lists the concrete steps inside it, "
        "and can be assigned to a part of the work.",
        "Every step is concrete enough that one part of the work could "
        "produce it.",
        "No stage name is repeated as one of the steps.",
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

    stages: Annotated[
        list[ProcessStage],
        UserLabel(phrase="the main stages", aliases="stages", guard=False),
    ] = Field(
        ...,
        description=(
            "The broad stages of the work, in order, each with the concrete "
            "steps inside it. A stage is not itself one of those steps."
        ),
        min_length=1,
    )

    @property
    def phases(self) -> list[str]:
        """The stage names, for consumers that need the flat order."""
        return [stage.name for stage in self.stages]

    @property
    def activities(self) -> list[str]:
        """Every step, in stage order, for consumers that need the flat list."""
        return [step for stage in self.stages for step in stage.steps]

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

    @model_validator(mode="after")
    def _stages_are_distinct_from_steps(self) -> Self:
        """A stage groups steps; a stage name is not one of the steps."""
        names = [stage.name.strip().casefold() for stage in self.stages]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                "Stage names must be distinct; these repeat: "
                + ", ".join(duplicates)
            )
        steps = {step.strip().casefold() for step in self.activities}
        overlap = sorted(set(names) & steps)
        if overlap:
            raise ValueError(
                "The stage(s) "
                + ", ".join(repr(name) for name in overlap)
                + " also appear as one of their own steps. A stage is a broad "
                "phase, not the action itself. Repair it in one of two ways: "
                "rename the stage to the phase the action belongs to (for "
                "example 'Prepare' or 'Submit') and keep the user's action as "
                "a step; or drop the duplicate step when the stage name "
                "already says it. Keep every other step the user described; do "
                "not invent a step to fill the stage."
            )
        return self


    def render(self, context: RenderContext) -> str:
        """Say the breakdown as a picture, not a field dump."""
        others = [
            person for person in self.participants if not _is_user_role(person)
        ]
        if not others:
            people = "You are the only person involved."
        elif len(others) == 1:
            people = f"You and {others[0]} are involved."
        else:
            people = f"You, {_series(others)} are involved."

        owner = self.orchestrating_component.strip()
        keeps = (
            "You keep it moving."
            if _is_user_role(owner)
            else f"{owner} keeps it moving."
        )

        parts = [
            f"{index} — {stage.name}: {'; '.join(stage.steps)}."
            for index, stage in enumerate(self.stages, 1)
        ]
        return f"The work has {len(parts)} parts. " + " ".join(
            [*parts, f"{people} {keeps}"]
        )

    @atomic_workflow_step(
        conversation_validation_rules=[
            WARM_OPEN,
            NO_EXECUTOR_MODE,
            SELF_ONLY_ROLE,
            GAP_ONE_POSSIBILITY,
        ],
    )
    @classmethod
    def generate_from_chat(
        cls,
        process_description: Annotated[
            str, "What the person already told you about how their work happens"
        ] = "",
    ) -> ProcessDefinition:
        """Explore how the person works, then return the stages and steps.

        The conversation has already opened; do not greet again. Say in one
        sentence what you are doing. If `process_description` already holds
        their answer, it is what they told you: do not ask "What do you do?"
        again. Otherwise ask "What do you do?" once. If their answer is a
        high-level summary ("I plan team events"), ask them to walk you through
        one example from start to finish. Ask for that one walk-through, not a
        list of details; do not interrogate the form's fields, the categories,
        or the approver. If their answer is a specific article, dish, or idea
        rather than what they do, ask one process question — "What do you
        actually do, step by step?" If they ask for a template or an example
        rather than describing their work, say the template comes after you
        understand the work, and ask what they do step by step.

        Listen, and let them talk. Follow the user's threads: one question per
        new part of the work. Do not name stages or structure what they say
        while they are still describing it. When you think you have it, ask
        "Is there anything else?" once. If they add something, take it in;
        then return the breakdown.

        Derive the breakdown from what they told you yourself; do not ask the
        user to supply it. Return each stage with the steps inside it:
        `stages: [{name, steps}]`. Keep their names for stages and steps. If
        the description names the stages, use those names and put the actions
        inside them as steps. When it gives only steps, group them into a few
        broad stages. A stage is not one of its steps repeated as a heading.
        List only the people or roles the description actually names; a step
        that says "submit for approval" does not name an approver, so leave the
        approver out. The role in charge is the person or role that keeps the
        work moving. If the user does it all, write the role they do with the
        user marker — for example "Expense Reporter (You)" — or "You" when no
        role is named; the marker makes it the user, not a separate person. Do
        not invent a bare job title. Do not invent people or steps the
        description does not support. A consequence of the work — the boss gets
        annoyed, the team reads it — is not a stage, and the recipient is not a
        participant in the work; only what the user does, and the people who do
        it with them, is in the breakdown. A name the user is unsure about —
        "I don't know if JD is John or a project" — is not a participant; leave
        it out. An example is not a fact.

        Return the complete ProcessDefinition.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body


_USER_ROLE_WORDS = frozenset(
    {"you", "yourself", "me", "i", "myself", "the user", "user"}
)


def _is_user_role(role: str) -> bool:
    """True for 'You' and for a role marked as the user, 'Role (You)'."""
    value = role.strip().casefold()
    return value in _USER_ROLE_WORDS or value.endswith("(you)")


def _series(items: list[str]) -> str:
    """A, B, and C — a sentence, not a list of labels."""
    values = [item.strip() for item in items if item.strip()]
    if len(values) <= 1:
        return values[0] if values else "nothing yet"
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"
