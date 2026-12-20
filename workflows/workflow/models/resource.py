# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from ..conversation_rules import NO_EXECUTOR_MODE
from .deliverable import Deliverable
from .process_definition import ProcessDefinition


class Resource(LLMValidated):
    """A document or piece of information the person already has that the work
    consumes or transforms — the material they hand you, not a person, a
    meeting, a format, or the thing they make.
    """

    _validation_rules: ClassVar[list[str]] = [
        "Where it comes from names a person or group of people, a system, a "
        "document, or a place; the material itself is named separately. A "
        "person or group is a valid origin (for example 'The organizer' with "
        "'meeting agenda'). If the source is also the material (for example "
        "the user's handwritten notes), the material must describe the same "
        "kind of thing, not a contradictory one such as a database. A list the "
        "user keeps only in their head ('mental list', 'in my head') is a "
        "valid material when that is where they keep it.",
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
    ] = Field(..., description="Where it comes from (a person, system, document, or place)", min_length=1)
    name: Annotated[
        str,
        UserLabel(phrase="what it is", aliases="name"),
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
    format: Annotated[
        str,
        UserLabel(phrase="what it looks like", aliases="format"),
    ] = Field(
        ...,
        description=(
            "What it looks like when it exists: its form or medium (e.g. 'a "
            "shared spreadsheet', 'a note on the phone', 'a printed flyer'), "
            "not what the material is called and not the action used to "
            "gather it"
        ),
        min_length=1,
    )
    deliverables: list[str] = Field(
        ...,
        description="The deliverables the work produces",
        min_length=1,
    )
    dependencies: Annotated[
        list[str],
        UserLabel(phrase="what it needs first", aliases="dependencies"),
    ] = Field(
        default_factory=list,
        description="Other things it needs first",
    )

    @atomic_workflow_step(conversation_validation_rules=[NO_EXECUTOR_MODE])
    @classmethod
    def generate_from_chat(
        cls,
        deliverables: list[Deliverable],
        analysis: Annotated[
            ProcessDefinition | None,
            "What the person has already told you about how their work happens",
        ] = None,
    ) -> Annotated[list[Resource], Field(min_length=1)]:
        """Help the person name the material they already have.

        The conversation has already opened; do not greet again. In a `continue`
        turn, say in one sentence what you are doing: finding the material they
        already have for the thing they make. Suggest one material at a time in
        a `continue` turn and let them confirm or correct it before you suggest
        the next. If they ask what you are doing or push back on a word, answer
        in one plain sentence in a `continue` turn and return to the material.
        If there is no process description, suggest the usual material anyway;
        never fail for that. Use the schema's fields to shape each suggestion;
        do not read the field names back. Only when the list is complete and the
        user has confirmed each material in earlier turns, return it with
        `success`; the framework then shows the finished list for final
        acceptance, not to confirm an individual material.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
