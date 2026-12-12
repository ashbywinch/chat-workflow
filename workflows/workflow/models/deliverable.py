# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
from __future__ import annotations

import re
from typing import Annotated, Any, ClassVar

from pydantic import Field, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE
from .process_definition import ProcessDefinition


def _name_words(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _mentions_one_of(value: str, candidates: list[str]) -> bool:
    """Whether *value* names one of *candidates*, allowing a broader audience."""
    words = _name_words(value)
    if not words:
        return True
    for candidate in candidates:
        candidate_words = _name_words(candidate)
        if _names_overlap(words, candidate_words):
            return True
    return False


def _names_overlap(left: set[str], right: set[str]) -> bool:
    """One name's words contain the other's, so they name the same artifact."""
    return bool(right and (left <= right or right <= left))


def _consumers_are_participants(
    result: list[Deliverable],
    inputs: dict[str, Any],  # lucidlint: ignore record-shape the step's inputs are its parameters
) -> str | None:
    """The output's consumer is a participant the process already names."""
    analysis = inputs.get("analysis")
    participants = getattr(analysis, "participants", None)
    if not participants:
        return None
    unknown = [
        deliverable.consumer
        for deliverable in result
        if deliverable.consumer.strip()
        and not _mentions_one_of(deliverable.consumer, participants)
    ]
    if not unknown:
        return None
    return (
        "The consumer "
        + ", ".join(f"'{name}'" for name in unknown)
        + " is not one of the process participants ("
        + ", ".join(participants)
        + "). Name a participant from the analysis, or ask the user to add "
        "the audience to the process before finishing."
    )


class Deliverable(LLMValidated):
    """One thing the person makes: the finished artifact their work produces."""

    _validation_rules: ClassVar[list[str]] = [
        "The quality check is one someone can apply when the thing is "
        "produced — not an after-the-fact outcome like 'no one complains' or "
        "'everyone is happy'. A completeness check (the required fields are "
        "present) is valid when that is the user's standard, even for a "
        "personal record that may be saved with only a name.",
        "What happens to it next says who receives it and what they do with it, "
        "or that it stays with the user and is not handed on. Where it is kept "
        "says where. Neither restates what it contains.",
        "If the thing's name alone is ambiguous, the explanation says what it contains.",
    ]

    name: Annotated[
        str,
        UserLabel(phrase="what you call it", aliases="name", guard=False),
    ] = Field(
        ...,
        description="What the person calls what they make, e.g. 'Meeting Minutes', 'Invoice PDF'",
        min_length=1,
    )
    description: Annotated[
        str | None,
        UserLabel(phrase="contents overview", aliases="description", guard=False),
    ] = Field(
        default=None,
        description="A short overview of what it contains — "
        "required unless the name alone is unambiguous (e.g. 'Invoice' is clear; "
        "'Widget' is not).",
    )
    consumer: Annotated[
        str,
        UserLabel(phrase="who it is for", aliases="consumer"),
    ] = Field(
        ...,
        description="Who uses or receives it (a person, role, or team); name the party only — what they do with it belongs in integration_points",
        min_length=1,
    )
    format: Annotated[
        str,
        UserLabel(phrase="what it looks like", aliases="format"),
    ] = Field(
        ...,
        description="What it looks like: its exact layout (e.g. 'one-page PDF', 'shared spreadsheet')",
        min_length=1,
    )
    success_criteria: Annotated[
        str,
        UserLabel(phrase="how you know it is good", aliases=("success criteria", "criteria")),
    ] = Field(
        ...,
        description=(
            "A check someone can apply when the thing is produced — not "
            "an after-the-fact outcome and not just its format"
        ),
        min_length=1,
    )
    integration_points: Annotated[
        str,
        UserLabel(phrase="who gets it next", aliases="integration points"),
    ] = Field(
        ...,
        description="Who receives it next, and what they do with it",
        min_length=1,
    )
    storage_requirements: Annotated[
        str,
        UserLabel(phrase="where it is kept", aliases="storage requirements"),
    ] = Field(
        ...,
        description="Where it is kept",
        min_length=1,
    )

    @model_validator(mode="after")
    def _parties_are_distinct(self) -> Deliverable:
        """The artifact is not its consumer, and the next step is not a repeat."""
        if self.consumer.strip().casefold() == self.name.strip().casefold():
            raise ValueError("consumer must be a person, role, or team, not the thing itself")
        if self.integration_points.strip().casefold() == self.consumer.strip().casefold():
            raise ValueError(
                "integration_points must say what happens to it next — who "
                "receives it and what they do with it — not repeat the consumer"
            )
        return self

    @atomic_workflow_step(
        conversation_validation_rules=[NO_EXECUTOR_MODE],
        result_validator=_consumers_are_participants,
    )
    @classmethod
    def generate_from_chat(
        cls,
        analysis: Annotated[
            ProcessDefinition | None,
            "What the person has already told you about how their work happens",
        ] = None,
    ) -> Annotated[list[Deliverable], Field(min_length=1)]:
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
