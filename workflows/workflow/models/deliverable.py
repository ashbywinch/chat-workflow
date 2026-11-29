# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
# lucidlint: ignore-file global-state the no-method rule is a prompt constant shared by the step
# lucidlint: ignore-file duplicate-module lucidlint#144: per-file mode pairs a one-class module's class with itself
from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.conversation_rules import WARM_OPEN
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import RenderContext, without_full_stop

from ..conversation_rules import NO_EXECUTOR_MODE
from .process_definition import ProcessDefinition

_NO_METHOD_ADVICE: tuple[str, str] = (
    "No method advice",
    "The assistant does not give tips, methods, structures, headings, "
    "examples, or a checklist for doing the work, and does not develop the "
    "domain content. It may acknowledge the request in one clause and return "
    "to the thing the user makes.",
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
        "If the thing's name alone is ambiguous, the explanation says what it "
        "contains.",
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

    def render(self, context: RenderContext) -> str:
        """Say one thing the user makes, in the user's words.

        The document's own shape comes first, then its audience and the facts
        about how it is used, as sentences. Labels ("Complete when", "Where it
        is kept") read as sections of the document and as process jargon; a
        confused user does not parse them.
        """
        summary = f"{self.name} — {self.description}" if self.description else self.name
        lines = [
            summary,
            f"It looks like: {without_full_stop(self.format)}.",
            f"It's for {without_full_stop(self.consumer)}.",
            f"You'll know it's done when {without_full_stop(self.success_criteria)}.",
        ]
        if self.integration_points:
            lines.append(f"{without_full_stop(self.integration_points)}.")
        if self.storage_requirements:
            lines.append(f"{without_full_stop(self.storage_requirements)}.")
        return "\n".join(lines)

    @model_validator(mode="after")
    def _parties_are_distinct(self) -> Deliverable:
        """The artifact is not its consumer, and the next step is not a repeat."""
        if self.consumer.strip().casefold() == self.name.strip().casefold():
            raise ValueError(
                "consumer must be a person, role, or team, not the thing itself"
            )
        if (
            self.integration_points.strip().casefold()
            == self.consumer.strip().casefold()
        ):
            raise ValueError(
                "integration_points must say what happens to it next — who "
                "receives it and what they do with it — not repeat the consumer"
            )
        return self

    @atomic_workflow_step(
        conversation_validation_rules=[WARM_OPEN, NO_EXECUTOR_MODE, _NO_METHOD_ADVICE],
    )
    @classmethod
    def generate_from_chat(
        cls,
        analysis: Annotated[
            ProcessDefinition | None,
            "What the person has already told you about how their work happens",
        ] = None,
    ) -> Annotated[list[Deliverable], Field(min_length=1)]:
        """Learn what the user makes, then propose its complete shape.

        Say in one sentence what you are doing — you help people describe what
        they end up with so it can be built — then ask one question about the
        thing they make. The thing may be personal — a meal plan, a trip plan,
        a letter — not only a work document; do not refuse because it is not for
        a job.

        The conversation has already opened; do not greet again. If the
        `analysis` or the conversation already names the thing they make, do
        not ask what they call it. Ask at most who it is for when that is not
        already clear; do not ask about its contents, its format, its check, or
        what happens to it next — you propose those. If they name a common thing
        (meeting minutes, invoices), you may say in one sentence what that kind
        usually contains as a check on their thing, but do not turn it into a
        follow-up question.

        A private working copy the user never shares is not the thing they
        make; it is something they already have. When several things are
        produced, the last one is the thing the consumer receives; the others
        are its sections. Stay at the level of the thing they make, not its
        contents. Do not ask them to paste their notes, read out what the thing
        contains, or share the actual material. If they offer their notes or
        say "let's start with the notes", say the notes come later and propose
        the shape now. Never praise their domain or develop its content;
        acknowledge an aside in one clause and return to the thing they make.

        If they ask for advice about the work itself — what it should look
        like, its headings, a format, a method, tips, an example, a checklist,
        or what you think — do not answer with the advice. Do not name a
        heading, section, layout, method, tip, example, or checklist, and do
        not ask another question: propose the complete shape now. A structure
        named in a chat turn is fragmented across turns and the complete
        proposal is lost.

        Once you have the thing they make and, if they gave it, who it is for,
        return the complete proposal. Derive the shape yourself; do not ask the
        user to supply it. Return one Deliverable per thing they make — the
        artifact they produce, not their working notes, their tools, or the
        meeting itself. Never return failure because the notes are thin:
        propose the usual shape for that kind of thing.

        The `analysis` is optional context. When it is None, the conversation
        alone is enough; never return failure because the process analysis is
        absent. Use their words for every part they covered. For every part
        they did not cover, propose what people in that domain usually use, and
        make it concrete: this is a proposal they will correct, so an empty or
        generic value is useless. In the user's words, for each thing:
        - name: what they call it.
        - description: what it contains, in one sentence; required unless the
          name alone is unambiguous.
        - consumer: the person, role, or team it is for — never the thing
          itself.
        - format: its exact layout, naming the parts it holds.
        - success criteria: a check someone can apply the moment it exists —
          not an outcome like "everyone is happy", and not just its shape.
        - integration points: who receives it next and what they do with it.
        - storage requirements: where it is kept.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
