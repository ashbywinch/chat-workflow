# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import Field, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE
from .process_definition import ProcessDefinition


class Deliverable(LLMValidated):
    """An information artifact the person's work produces — a document, record,
    file, message, or dataset that a component can return and store; not a
    physical object, an event, or an action.
    """

    _validation_rules: ClassVar[list[str]] = [
        "Each object evaluation criterion must be a check on the finished artifact "
        "itself, evaluable from that artifact and domain knowledge alone — not "
        "an outcome observed afterwards.",
        "What happens to it next says who receives it and what they do with it, "
        "or that it stays with the user and is not handed on. It does not "
        "restate what it contains.",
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
        description=(
            "Who uses or receives it (a person, role, or team), including "
            "occasional or ad-hoc readers the user mentions; name only who they "
            "are — what they do with it belongs in integration_points"
        ),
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
    object_evaluation_criteria: Annotated[
        str,
        UserLabel(phrase="how you know it is good", aliases=("success criteria", "evaluation criteria", "criteria")),
    ] = Field(
        ...,
        description=(
            "A check on the finished artifact itself that someone with domain "
            "knowledge can apply from the artifact alone — not an outcome "
            "observed afterwards and not just its format"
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

    @atomic_workflow_step(conversation_validation_rules=[NO_EXECUTOR_MODE])
    @classmethod
    def generate_from_chat(
        cls,
        analysis: Annotated[
            ProcessDefinition | None,
            "What the person has already told you about how their work happens",
        ] = None,
    ) -> Annotated[list[Deliverable], Field(min_length=1)]:
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
