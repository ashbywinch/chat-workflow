# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
# lucidlint: ignore-file global-state the no-method rule is a prompt constant shared by the step
# lucidlint: ignore-file duplicate-module lucidlint#144: per-file mode pairs a one-class module's class with itself
from __future__ import annotations

import re
from typing import Annotated, Any, ClassVar

from pydantic import ConfigDict, Field, model_validator

from chat_workflow import workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.conversation_rules import WARM_OPEN
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE
from .process_definition import ProcessDefinition

_NO_METHOD_ADVICE: tuple[str, str] = (
    "No method advice",
    "The assistant does not give tips, methods, structures, headings, "
    "examples, or a checklist for doing the work, and does not develop the "
    "domain content. It may acknowledge the request in one clause and return "
    "to the thing the user makes.",
)


def _name_words(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _mentions_one_of(value: str, candidates: list[str]) -> bool:
    """Whether *value* names one of *candidates*, allowing a broader audience."""
    words = _name_words(value)
    if not words:
        return True
    for candidate in candidates:
        candidate_words = _name_words(candidate)
        if candidate_words and (words <= candidate_words or candidate_words <= words):
            return True
    return False


def _consumers_are_participants(result: list[Deliverable], inputs: dict[str, Any]) -> str | None:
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
    """One thing the person makes."""

    model_config = ConfigDict(title="what you make")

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
        UserLabel(phrase="what it is", aliases="description", guard=False),
    ] = Field(
        default=None,
        description="Plain-English description of what it contains — "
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

    @workflow_step(
        conversation_validation_rules=[WARM_OPEN, NO_EXECUTOR_MODE, _NO_METHOD_ADVICE],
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
        """Learn what the user makes, starting from what they already told you.

        You help the user describe what they end up with so it can be built.
        Start with one open question about what a finished one looks like, and
        let the user describe it in their own words. The consumer is one of the
        participants in the analysis; if the audience is not listed, use the
        person who owns and distributes the artifact.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
