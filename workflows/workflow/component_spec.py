# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentSpec model — defines what a component is responsible for."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import ConfigDict, Field, field_validator

from chat_workflow import Session, atomic_workflow_step, composite_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.confirmation import ConfirmationOptions, confirm_draft
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import RenderContext

from .conversation_rules import CONFIRM_THE_DRAFT, SELF_ONLY_ROLE

# Activity nouns the model reaches for when it should name the artifact.
# A deterministic guard: the LLM judge handles the general case, but these
# exact words are the ones that repeat across retries.
_ABSTRACT_ACTIVITY_NAMES = frozenset(
    {
        "approval",
        "distribution",
        "review",
        "analysis",
        "planning",
        "tracking",
        "reporting",
        "processing",
    }
)

# A suffix that names how the work is organised, not the artifact it
# produces. "MeetingNotesWorkflow" and "Review Process" are containers for
# work; the artifact is "MeetingNotes" and "Review Notes".
_ABSTRACT_PROCESS_SUFFIXES = frozenset({"workflow", "process", "system"})


def concrete_artifact_name_error(value: str) -> str | None:
    """The reason a name is a process, not the artifact; None when it is one."""
    words = value.strip().split()
    if not words:
        return None
    last = words[-1]
    folded = last.casefold()
    if folded in _ABSTRACT_ACTIVITY_NAMES:
        return (
            f"'{value}' ends with the activity '{folded}'. Name the artifact "
            "it produces, for example 'Minutes Distribution Record', "
            "'Approval Record', 'Review Notes'."
        )
    for suffix in _ABSTRACT_PROCESS_SUFFIXES:
        if not folded.endswith(suffix):
            continue
        stem = last[: -len(suffix)].rstrip("-_ ")
        example = " ".join([*words[:-1], stem] if stem else words[:-1]) or None
        hint = (
            f"Name the artifact itself, for example '{example}'."
            if example
            else "Name the artifact it produces."
        )
        return (
            f"'{value}' names a {suffix}, not the artifact the work produces. "
            f"{hint}"
        )
    return None


class ComponentSpec(LLMValidated):
    """A part of the work: what it covers, who owns it, and what it produces."""

    model_config = ConfigDict(title="a part of the work")

    _validation_rules: ClassVar[list[str]] = [
        # The name is enforced by the `_name_is_a_concrete_artifact` field
        # validator: it is a structural check, not a domain-quality rule.
        "A part is one artifact, not a pipeline. A name or purpose that "
        "describes a transformation from one artifact to another names a "
        "process; the part is the artifact the work produces, not the stages "
        "that produce it.",
        # Q1 — overall responsibility. May span subparts, because those
        # are other parts; it is one coherent reason to change.
        "The overall responsibility states the end-to-end responsibility this part of the work "
        "delivers: one coherent outcome for one group of people who would ask "
        "for it to change. It may include work this part delegates to "
        "other parts; it must not combine unrelated responsibilities.",
        # Q2 — own responsibility. No subparts, existing or latent.
        "The scope states what this part of the work itself does, as "
        "opposed to other parts. It describes exactly one artifact — the "
        "data members of the model this part defines — and the work that "
        "produces and changes it. Several operations on that artifact "
        "(creating, updating, reviewing, approving, sending it) are one "
        "artifact, not several. A part of the work that is itself an artifact — a section "
        "with its own content, audience, or quality criteria (for example a "
        "strategy section or a financial projection inside a business plan), a "
        "separate record, deliverable, or unrelated technical work such as "
        "parsing or file handling — is a latent subpart and does not "
        "belong here. It also states at least one thing it does not do (out of "
        "scope); naming the adjacent part's or another role's work is "
        "enough, and it does not need to enumerate unrelated activities. A "
        "workflow step on the same artifact (reviewing, approving, sending it) "
        "is in scope; do not treat it as a separate artifact merely because it "
        "could be a standalone deliverable — only a distinct record or "
        "deliverable of its own belongs in another part.",
        "The thing belongs to the capacity whose job includes it, which may "
        "be the user. Use 'the person it belongs to' only when the thing is "
        "that person's own work; for a maintenance manager's sign-off sheet, "
        "it is the maintenance manager. A person who supplies the input is "
        "valid when the thing is their own work: a note-taker's own notes "
        "belong to the note-taker. They are not the person only when someone "
        "else is accountable for the thing. If the user does the work and is "
        "accountable, that is valid even when another person traditionally "
        "keeps that kind of thing; do not replace the user with a domain "
        "assumption. Propose likely people from domain knowledge and confirm "
        "them.",
    ]

    name: Annotated[
        str,
        UserLabel(phrase="what you call it", aliases="name", guard=False),
    ] = Field(
        ...,
        description="The name of the part, in the user's words.",
        min_length=1,
    )
    purpose: Annotated[
        str,
        UserLabel(phrase="what it is for", aliases="purpose", guard=False),
    ] = Field(
        ...,
        description=(
            "The end-to-end responsibility this part delivers — one "
            "coherent outcome for one group of people. It may include work "
            "delegated to other parts."
        ),
        min_length=1,
    )
    scope_description: Annotated[
        str,
        UserLabel(phrase="what it covers", aliases=("scope description", "scope")),
    ] = Field(
        ...,
        description=(
            "What this part itself does, as opposed to other parts. "
            "One artifact — the data members of the model it defines — and the "
            "operations that produce and change it; no part of the work that is "
            "itself an artifact (a section with its own content, audience, or "
            "quality), no separate record or deliverable, no unrelated "
            "technical work. Also states what is out of scope."
        ),
        min_length=1,
    )
    owner_role: Annotated[
        str,
        UserLabel(phrase="who it belongs to", aliases=("owner role", "owner")),
    ] = Field(
        ...,
        description=(
            "The capacity the artifact belongs to — the role whose job "
            "includes it. A role the user does themselves is written '<role> "
            "(You)', for example 'Expense Reporter (You)', or 'You' when "
            "there is no role name. 'Owner' only when the artifact is the "
            "owner's own work; for example Maintenance Manager (You) for a "
            "cleaning sign-off sheet."
        ),
        min_length=1,
    )
    required_inputs: Annotated[
        list[str],
        UserLabel(phrase="what it needs to start", aliases=("required inputs", "inputs")),
    ] = Field(
        ...,
        description=(
            "Names of inputs this part needs from other parts or from outside the workflow"
        ),
    )
    component_type: Annotated[
        Literal["value_stream", "artifact_producing", "planning_service"],
        UserLabel(
            phrase="what kind of thing it is",
            aliases=("component type", "artifact producing", "produces"),
        ),
    ] = Field(
        ...,
        description=(
            "One of: value_stream (someone is accountable for a continuous "
            "result or KPI), artifact_producing (it produces a document), "
            "planning_service (it plans or coordinates work). The stored value "
            "stays in the result."
        ),
    )
    incidental_notes: Annotated[
        str,
        UserLabel(phrase="anything else you mentioned", aliases="incidental notes"),
    ] = Field(
        "",
        description=("Any incidental details the user mentioned about how the work is done"),
    )

    def render(self, context: RenderContext) -> str:
        """Say one part of the work in the user's words."""
        lines = [f"{self.name} — {self.purpose}"]
        if self.scope_description:
            # The value may state what is *out* of scope ("Does not cover the
            # agenda"), so a "Covers:" label would contradict it.
            lines.append(f"What it does and doesn't cover: {self.scope_description}")
        if self.owner_role:
            lines.append(f"Owned by: {self.owner_role}")
        return "\n".join(lines)

    @field_validator("name")
    @classmethod
    def _name_is_a_concrete_artifact(cls, value: str) -> str:
        error = concrete_artifact_name_error(value)
        if error:
            raise ValueError(error)
        return value

    @field_validator("owner_role")
    @classmethod
    def _owner_is_a_capacity(cls, value: str) -> str:
        """A first-person owner is the user; say "You", not "I"."""
        if value.strip().casefold() in {"i", "me", "myself", "the user", "user"}:
            return "You"
        return value

    @composite_workflow_step
    @classmethod
    def identify_from_chat(
        cls,
        analysis: Annotated[
            ProcessDefinition,
            "What the person has told you about how their work happens",
        ],
        inputs: Annotated[list[Resource], "Documents or information the person already has"],
        outputs: Annotated[list[Deliverable], "What the person makes"],
        existing_components: Annotated[
            list[str] | None,
            "Parts already identified; include them and add any that are missing",
        ] = None,
        session: Annotated[Session, "The chat session"] = None,  # type: ignore[assignment]  # the step decorator injects the session
    ) -> Annotated[list[ComponentSpec], Field(min_length=1)]:
        """Derive the parts of the user's work, then confirm the set.

        The parts are derived from the analysis and the outputs, shown to the
        user in their words, and confirmed or corrected in one conversation.
        """
        draft = cls._draft_components(
            analysis=analysis,
            inputs=inputs,
            outputs=outputs,
            existing_components=existing_components,
            session=session,
        )
        already_shown = {name for name in existing_components or []}
        if already_shown and {part.name for part in draft} <= already_shown:
            # The gap resolution asks again with the set it already confirmed.
            # Showing and confirming the same parts a second time is repetition.
            return draft
        shown = [
            part
            for part in draft
            if part.name.strip().casefold()
            not in {name.strip().casefold() for name in already_shown}
        ]
        # The proposal is one turn, whether it is the whole set or only the
        # parts added to a set the user already confirmed.
        return confirm_draft(
            session=session,
            draft=draft,
            step=cls._confirm_components,
            options=ConfirmationOptions(
                proposal=shown or draft,
                changed=bool(already_shown),
                note="Everything else stays as we agreed." if already_shown else None,
            ),
        )

    @atomic_workflow_step(chat=False, single_turn=True)
    @classmethod
    def _draft_components(
        cls,
        analysis: Annotated[
            ProcessDefinition,
            "What the person has told you about how their work happens",
        ],
        inputs: Annotated[list[Resource], "Documents or information the person already has"],
        outputs: Annotated[list[Deliverable], "What the person makes"],
        existing_components: Annotated[
            list[str] | None,
            "Parts already identified; include them and add any that are missing",
        ] = None,
    ) -> Annotated[list[ComponentSpec], Field(min_length=1)]:
        """Derive the parts of the user's work from the analysis.

        The analysis, inputs and outputs are established facts. The parts are derived from its stages and steps. The owner of
        each part is the person or role whose job includes producing or maintaining that part.
        `analysis.orchestrating_component` is the owner only when that role does the work; use
        `analysis.participants` for a part another participant produces — a
        note-taker's notes belong to the note-taker, while the minutes belong to the coordinator. If the analysis says "I" or
        "me", write the role the notes or participants describe with the user marker — for example "Expense Reporter (You)" —
        or "You" when there is no role name; the marker makes it the user, not a separate person. Never return failure because
        the role is written as a pronoun, and never return failure because the analysis
        does not name the parts directly: each stage is work on some part, and naming
        that part is your job. Include the parts in `existing_components` and add any
        that are missing. Do not ask the user anything: derive the complete set and
        return it.

        Each part is one artifact, not a pipeline. If the work turns one thing into another, the part is the artifact
        it produces; do not name the transformation or list its stages. A stage that merely drafts, reviews or sends
        another part's thing belongs to that part. For each, say what it does end to end and at least one thing it does
        not do.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body

    @atomic_workflow_step(
        conversation_validation_rules=[SELF_ONLY_ROLE, CONFIRM_THE_DRAFT]
    )
    @classmethod
    def _confirm_components(
        cls,
        draft: Annotated[
            list[ComponentSpec],
            "The complete set of parts already derived from the analysis",
        ],
    ) -> Annotated[list[ComponentSpec], Field(min_length=1)]:
        """The parts were shown with one confirm-or-correct question, and the user is
        answering it. Do not show the set again and do not repeat that question.

        Do not re-present the whole set. When the user confirms, return the set in the same response; do not ask for a second
        confirmation. If they correct a part, or add a requirement that belongs to an existing part, update that part and
        return the corrected set; the framework shows the change. If the requirement is a new artifact, propose a new part. If
        the user says the parts are not separate jobs, explain that those jobs are steps inside the one part and return the
        set. If they ask about the flow, handoffs, or decision points, answer in one or two sentences in a continue message,
        using the analysis' stages, and wait for their response. If they give new information, use a continue turn to propose
        the new or updated parts; you are not out of turns. Ask only about a gap the draft cannot fill; do not ask the user to
        name a part, say who owns it, or describe a stage the analysis already lists.
            
            
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body



from .models.deliverable import Deliverable  # noqa: E402 — after the class, to break the model cycle
from .models.process_definition import ProcessDefinition  # noqa: E402 — after the class, to break the cycle
from .models.resource import Resource  # noqa: E402 — after the class, to break the model cycle




