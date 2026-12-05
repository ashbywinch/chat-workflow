# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentSpec model — defines what a component is responsible for."""

from __future__ import annotations

import re
from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field, field_validator, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from .conversation_rules import SELF_ONLY_ROLE

# Activity nouns the model reaches for when it should name the artifact.
# A deterministic guard: the LLM judge handles the general case, but these
# exact words are the ones that repeat across retries.
_ABSTRACT_ACTIVITY_NAMES = frozenset(
    {
        "approval",
        "archiving",
        "analysis",
        "distribution",
        "emailing",
        "filing",
        "planning",
        "processing",
        "publishing",
        "reporting",
        "review",
        "reviewing",
        "sending",
        "tracking",
        "updating",
    }
)

# A suffix that names how the work is organised, not the artifact it
# produces. "MeetingNotesWorkflow" and "Review Process" are containers for
# work; the artifact is "MeetingNotes" and "Review Notes".
_ABSTRACT_PROCESS_SUFFIXES = frozenset({"workflow", "process", "system"})

# Agent nouns name the person or tool that does the work, not the artifact.
# "Emailer" and "Meeting Minutes Emailer" are the activity nouned; the
# artifact is "Minutes Email" or "Meeting Minutes". A domain noun is a thing
# the person names, keeps, and can point at, not the agent that acts on it.
_AGENT_NOUNS = frozenset(
    {
        "approver",
        "archiver",
        "assistant",
        "automator",
        "builder",
        "checker",
        "coordinator",
        "creator",
        "distributor",
        "editor",
        "emailer",
        "expert",
        "filer",
        "forwarder",
        "generator",
        "handler",
        "helper",
        "manager",
        "notifier",
        "organizer",
        "planner",
        "processor",
        "publisher",
        "receiver",
        "reporter",
        "reviewer",
        "scheduler",
        "sender",
        "specialist",
        "submitter",
        "tracker",
        "updater",
        "validator",
    }
)


def _agent_noun_error(value: str) -> str | None:
    """The reason a name is an agent noun, not an artifact; None when it is not."""
    folded = value.casefold()
    for agent in _AGENT_NOUNS:
        if folded == agent or (folded.endswith(agent) and len(folded) > len(agent)):
            return (
                f"'{value}' names the activity or the person doing it (the "
                f"agent noun '{agent}'), not the artifact. Name the domain "
                "thing the work produces, for example 'Meeting Minutes', "
                "'Minutes Email', 'Approval Record'."
            )
    return None


def component_class_name(value: str) -> str:
    """The Python class-name form of a component's display name.

    "Raw Notes" and "RawNotes" are the same component; the display name may
    carry spaces, the class name may not.
    """
    parts = [part for part in re.split(r"[^A-Za-z0-9]+", value) if part]
    return "".join(part[:1].upper() + part[1:] for part in parts) or value


def concrete_artifact_name_error(value: str) -> str | None:
    """The reason a name is a process, not the artifact; None when it is one."""
    words = value.strip().split()
    if not words:
        return None
    last = words[-1]
    folded = last.casefold()
    agent_error = _agent_noun_error(last)
    if agent_error:
        return agent_error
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
    """A component: one artifact kind, its scope, its owner, and its steps."""

    model_config = ConfigDict(title="a component")

    _validation_rules: ClassVar[list[str]] = [
        # The name is enforced by the `_name_is_a_concrete_artifact` field
        # validator: it is a structural check, not a domain-quality rule.
        "A component produces one artifact kind, not a pipeline. A name or "
        "purpose that describes a transformation from one artifact to another "
        "names a process; the component is named after the artifact kind it "
        "produces, not the steps that produce it.",
        # Q1 — overall responsibility. May span other components; it is one
        # coherent reason to change.
        "The overall responsibility states the end-to-end responsibility this "
        "component delivers: one coherent outcome for one group of people who "
        "would ask for it to change. It may include work this component "
        "delegates to other components; it must not combine unrelated "
        "responsibilities.",
        # Q2 — own responsibility. No other components, existing or latent.
        "The scope states what this component itself does, as opposed to "
        "other components. It describes exactly one artifact kind — the data "
        "members of the model this component defines — and the work that "
        "produces and changes its instances. Several operations on that "
        "artifact (creating, updating, reviewing, approving, sending it) are "
        "one artifact kind, not several. A distinct artifact kind — a section "
        "with its own content, audience, or quality criteria (for example a "
        "strategy section or a financial projection inside a business plan), a "
        "separate record or deliverable, or unrelated technical work such as "
        "parsing or file handling — is another component and does not belong "
        "here. It also states at least one thing it does not do (out of "
        "scope); naming the adjacent component's or another role's work is "
        "enough, and it does not need to enumerate unrelated activities. A "
        "workflow step on the same artifact kind (reviewing, approving, "
        "sending it) is in scope; do not treat it as a separate artifact "
        "merely because it could be a standalone deliverable — only a "
        "distinct record or deliverable belongs in another component.",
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
        "Each entry in `required_inputs` copies the material name of one "
        "workflow input exactly — the input's `format`, not where it comes "
        "from (`source`). A role, person, system, or place is never a required "
        "input; it is where the material comes from. Do not rename, shorten, "
        "or describe the material; the coverage check compares the names.",
        "A component is a domain noun: one artifact kind, the thing someone "
        "names, keeps, and can point at. It is not a nouned verb or an agent "
        "noun — 'Emailer', 'Sender', 'Notifier', 'Approver', 'Reviewer', "
        "'Manager' — which names the activity or the person doing it. A step "
        "is a verb: something done to that artifact. Any action on the "
        "artifact — emailing, sending, reviewing, approving, publishing, "
        "filing, archiving, updating — is a step of the component that owns "
        "the artifact, not a new component. A new component exists only when "
        "the work produces a distinct artifact kind with its own name, "
        "audience, or record.",
    ]

    name: Annotated[
        str,
        UserLabel(phrase="what you call it", aliases="name", guard=False),
    ] = Field(
        ...,
        description=(
            "The name of the component, in the user's words — a domain noun "
            "naming the artifact, not a verb, a nouned verb, or an agent noun "
            "(e.g. 'Meeting Minutes', not 'Write Minutes', 'Email Minutes', or "
            "'Minutes Emailer')."
        ),
        min_length=1,
    )
    purpose: Annotated[
        str,
        UserLabel(phrase="what it is for", aliases="purpose", guard=False),
    ] = Field(
        ...,
        description=(
            "The end-to-end responsibility this component delivers — one "
            "coherent outcome for one group of people. It may include work "
            "delegated to other components."
        ),
        min_length=1,
    )
    scope_description: Annotated[
        str,
        UserLabel(
            phrase="what it covers and doesn't cover",
            aliases=("scope description", "scope"),
        ),
    ] = Field(
        ...,
        description=(
            "What this component itself does, as opposed to other components. "
            "One artifact kind — the data members of the model it defines — and "
            "the operations that produce and change its instances; no distinct "
            "artifact kind (a section with its own content, audience, or "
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
            "Material names copied exactly from the workflow's inputs (each "
            "input's `format`) for every material this component needs. A "
            "role or person is where the material comes from, not an input."
        ),
    )
    steps: Annotated[
        list[str],
        UserLabel(phrase="the steps it does", aliases=("steps",)),
    ] = Field(
        default_factory=list,
        description=(
            "The process steps this component performs, copied from the "
            "analysis in the user's words. Every step of the process has "
            "exactly one component; this component performs at least one."
        ),
    )
    document: Annotated[
        str,
        UserLabel(
            phrase="what kind of document it makes",
            aliases=("document", "document kind"),
            guard=False,
        ),
    ] = Field(
        "",
        description=(
            "The kind of document this component produces — for example 'a "
            "report', 'meeting minutes', 'a plan'. Leave empty when the "
            "component is responsible for a metric. Exactly one of document "
            "and metric is filled."
        ),
    )
    metric: Annotated[
        str,
        UserLabel(
            phrase="the metric it is responsible for",
            aliases=("metric",),
            guard=False,
        ),
    ] = Field(
        "",
        description=(
            "The metric this component is responsible for — for example "
            "'customer churn rate'. Leave empty when the component produces a "
            "document. Exactly one of document and metric is filled."
        ),
    )
    incidental_notes: Annotated[
        str,
        UserLabel(phrase="anything else you mentioned", aliases="incidental notes"),
    ] = Field(
        "",
        description=("Any incidental details the user mentioned about how the work is done"),
    )


    @field_validator("name")
    @classmethod
    def _name_is_a_concrete_artifact(cls, value: str) -> str:
        # The display name and its class-name form must both name an artifact:
        # the component uses the class-name form, the user reads the display
        # name.
        error = concrete_artifact_name_error(
            value
        ) or concrete_artifact_name_error(component_class_name(value))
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

    @model_validator(mode="after")
    def _exactly_one_output(self) -> ComponentSpec:
        """A component produces a document or owns a metric, exactly one."""
        if bool(self.document.strip()) == bool(self.metric.strip()):
            raise ValueError(
                "A component produces a document or is responsible for a "
                "metric; fill exactly one of 'document' and 'metric'."
            )
        return self

    @atomic_workflow_step(conversation_validation_rules=[SELF_ONLY_ROLE])
    @classmethod
    def generate_from_chat(
        cls,
        analysis: Annotated[
            ProcessDefinition,
            "What the person has told you about how their work happens",
        ],
        inputs: Annotated[list[Resource], "Documents or information the person already has"],
        outputs: Annotated[list[Deliverable], "What the person makes"],
        existing_components: Annotated[
            list[str] | None,
            "Components already identified; include them and add any that are missing",
        ] = None,
    ) -> Annotated[list[ComponentSpec], Field(min_length=1)]:
        """Help the person see their work as components.

        Say in one sentence what you are doing: grouping the steps they
        described into the things they produce or maintain. Propose the
        components you see, one at a time, and ask them to confirm or correct
        each one. Each component is one kind of thing; include the steps that
        produce or act on it. Name the owner from the person or role whose job
        includes it: use the orchestrating role only when that role does the
        work, otherwise use the participant who does. Write the user's own role
        as "<role> (You)" or "You". Do not ask the user to list the components;
        propose the set and let them correct it.

        If the work turns one thing into another, name the component after the
        thing it produces, not the transformation. A step that only drafts,
        reviews or sends another component's thing belongs to that component.
        For each component, say what it does end to end and one thing it does
        not do.

        Each component produces one document or owns one metric. Propose which
        one from the work; do not ask the user to choose. A component that
        coordinates work produces the document it coordinates. If the analysis
        writes the user's role as "I" or "me", use the role the notes or
        participants describe with the user marker, or "You" if there is no
        role name. Never return failure because the role is a pronoun or the
        components are not named directly; proposing the set is your job.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body


from .models.deliverable import Deliverable  # noqa: E402 — after the class, to break the model cycle
from .models.process_definition import ProcessDefinition  # noqa: E402 — after the class, to break the cycle
from .models.resource import Resource  # noqa: E402 — after the class, to break the model cycle



