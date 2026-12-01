# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE
from .deliverable import Deliverable
from .process_definition import ProcessDefinition


class Resource(LLMValidated):
    """A document or piece of information the person already has that might be useful.

    User facing label: "documents or information you already have that might be useful".
    """

    model_config = ConfigDict(
        title="documents or information you already have that might be useful"
    )

    _validation_rules: ClassVar[list[str]] = [
        "Where it comes from names a person or group of people, a system, a "
        "document, or a place; what it looks like is described separately. A "
        "person or group is a valid origin (for example 'The organizer' with "
        "'meeting agenda'). If the thing is itself the material (for example "
        "handwritten notes), what it looks like must describe the same kind of "
        "material, not a contradictory one such as a database. A list the user "
        "keeps only in their head ('mental list', 'in my head') is a valid "
        "form when that is where they keep it.",
        "The check is one the user can apply to the finished thing — it says "
        "what must be there, not how they gather it, and not an after-the-fact "
        "outcome like 'no one complains'. A statement that every named part is "
        "represented in the finished thing ('every shelf and drawer has an "
        "entry') is a check on the thing, not an outcome.",
        "A thing must not depend on itself.",
        "A document or piece of information they already have is an input the "
        "work consumes or transforms, never the deliverable the work produces, "
        "the people it is for, or the deliverable's format. If the thing is the "
        "result the work creates — the plan, the report, the minutes, the "
        "invoice — it is the deliverable, not an input. A list of steps or a "
        "method is not something they already have either.",
    ]

    source: Annotated[
        str,
        UserLabel(phrase="where it comes from", aliases="source"),
    ] = Field(
        ..., description="Where it comes from (a person, system, document, or place)", min_length=1
    )
    format: Annotated[
        str,
        UserLabel(phrase="what it is", aliases="format"),
    ] = Field(
        ...,
        description=(
            "The material itself, in the user's words (e.g. 'the agenda', "
            "'the attendee list', 'handwritten notes', 'a recording'), not "
            "just a medium like 'a document' and not the action used to "
            "gather it"
        ),
        min_length=1,
    )
    dependencies: Annotated[
        list[str],
        UserLabel(phrase="what it needs first", aliases="dependencies"),
    ] = Field(
        default_factory=list,
        description="Other things it needs first",
    )
    validation_criteria: Annotated[
        str,
        UserLabel(
            phrase="how you know you have everything",
            aliases=("validation criteria", "criteria"),
        ),
    ] = Field(
        ...,
        description=(
            "A check the user can apply when the resource is produced to know "
            "nothing is missing — not a restatement of how they gather it and "
            "not an after-the-fact outcome"
        ),
        min_length=1,
    )

    @atomic_workflow_step(conversation_validation_rules=[NO_EXECUTOR_MODE])
    @classmethod
    def generate_from_chat(
        cls,
        deliverables: Annotated[list[Deliverable], "What the person makes"],
        analysis: Annotated[
            ProcessDefinition | None,
            "What the person has already told you about how their work happens",
        ] = None,
    ) -> Annotated[list[Resource], Field(min_length=1)]:
        """Help the person name the material they already have.

        The conversation has already opened; do not greet again. Say in one
        sentence what you are doing: finding the material they already have for
        the thing they make. Propose the material people usually have for that
        kind of work as a starting list — the notes they took, the agenda, the
        attendee list, the ingredients they bought, a recording — and ask them
        to correct it. Propose each item as something a person could hand you.
        A person, a meeting, a format, or the thing they make is not the
        material itself; the material is what they hand you. If they ask what
        you are doing or push back on a word, answer in one plain sentence and
        return to the material. If there is no process description, propose the
        usual material anyway; never fail for that. Use the schema's fields to
        shape each proposal; do not read the field names back. When the list is
        complete, return it; the framework shows it.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body





