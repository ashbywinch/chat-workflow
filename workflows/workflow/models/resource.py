# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import RenderContext, without_full_stop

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

    def render(self, context: RenderContext) -> str:
        """Say one document or piece of information the person already has, in their words."""
        lines = [f"{self.source} — {self.format}"]
        if self.dependencies:
            lines.append(f"Needs {'; '.join(self.dependencies)} first.")
        lines.append(f"You have everything when {without_full_stop(self.validation_criteria)}.")
        return "\n".join(lines)

    @atomic_workflow_step(
        single_turn=True,
        conversation_validation_rules=[NO_EXECUTOR_MODE],
    )
    @classmethod
    def generate_from_chat(
        cls,
        deliverables: Annotated[list[Deliverable], "What the person makes"],
        analysis: Annotated[
            ProcessDefinition | None,
            "What the person has already told you about how their work happens",
        ] = None,
    ) -> Annotated[list[Resource], Field(min_length=1)]:
        """Derive the documents or information people usually already have for this kind of work.

        The deliverables and any analysis are established. A single deliverable is enough: use its name and description to
        propose the documents or information people usually already have. A document or piece of information they already
        have is concrete — the notes
        they took, the agenda, the attendee list, the ingredients they bought, a recording. Use what the deliverable and the
        analysis say: what it is made from, and what the person would already have for that kind of work. It is not an activity
        ("the meetings I attend", "the meeting happening") and never the deliverable itself, the people it is for, or its
        format: "the family" is who the plan is for, and "one-page plan" is the plan's format, not a document or piece of information you already have.
        A template, a blank form, or the headings are the deliverable's format, not a document or piece of information. A person is not a document or piece of information: the document or information is what they hand you (their notes, their list), and the person is where it comes from. A meeting is not a document or piece of information either; the notes or the agenda from it are. Use a noun phrase a person could hand you. Derive the list yourself; do not ask the user to supply it, and do not return
        failure because there is no process description. For each, in the user's words:
        - where it comes from: the person, place, system, or document, not the act of getting it;
        - what it is: the material itself, named concretely (for example "the agenda", "the attendee list", "handwritten notes", "a recording"), not just "a document";
        - what it needs first, if anything;
        - the check they apply: something true of the finished thing, not an action, an outcome, or a state of mind. Start
          the check with the thing, not with "you".
        Return the complete list.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body





