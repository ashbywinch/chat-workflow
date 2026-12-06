# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""Domain specification models for workflow components.

ComponentDomainSpec captures the domain-level understanding of a business
artifact — what it means in the user's world, what fields it has, and what
quality makes it excellent. This is pure domain language, free of any
Python or Pydantic implementation details.
"""

from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field, field_validator

from chat_workflow import workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated

from .component_domain_field import ComponentDomainField
from .component_interaction_context import ComponentInteractionContext
from .component_spec import (
    ComponentSpec,
    component_class_name,
    concrete_artifact_name_error,
)


def _name_must_be_agreed(
    spec: ComponentDomainSpec,
    inputs: dict[str, object],  # lucidlint: ignore record-shape the step's inputs are its parameters
) -> str | None:
    """The agreed component name is a fact, not a choice in this conversation."""
    responsibilities = inputs["responsibilities"]
    assert isinstance(responsibilities, ComponentSpec)
    agreed = component_class_name(responsibilities.name)
    if spec.name == agreed:
        return None
    return f"The name must be exactly '{agreed}', the agreed component name. Return the same spec with that name."


class ComponentDomainSpec(LLMValidated):
    """Domain-level specification for a business artifact.

    Captures what the artifact represents in the user's domain, the
    fields it contains, holistic quality criteria, and who owns it.
    The name must match the corresponding ComponentSpec.name.
    """

    model_config = ConfigDict(title="the artifact")

    _validation_rules: ClassVar[list[str]] = [
        "The spec describes one artifact kind — the component this conversation "
        "is for — not the whole workflow or another component. Its fields are "
        "the artifact's own fields; a field that is another component's whole "
        "artifact belongs to that component.",
        "The expert_role is the agent's domain expertise — the role the agent "
        "acts as when helping with this artifact. It may equal the owner_role "
        "or name a specialist helping the owner. It is not a generic label "
        "('Reviewer', 'Expert', 'Analyst', 'Assistant', 'Helper') and not the "
        "person who supplies the input unless they are that specialist.",
        # Rules about rules: what_good_looks_like is the standard the component
        # will be judged against, so each entry must be something a reader can
        # evaluate without guessing the author's intent.
        "Each entry in what_good_looks_like is one requirement. A reader must be "
        "able to check the entry as one pass/fail. If the entry has two parts "
        "that can fail independently, it is two entries.",
        "A quality word carries its standard. 'Concise', 'readable', 'polite' "
        "are fine: their standard is intrinsic and shared. 'Complete' (with "
        "respect to what?), 'sufficient' (for what?), 'appropriate' (to what?), "
        "'specific' (about what?), 'clear' (to whom, or by what standard?) must "
        "name their reference or be replaced by the parts that must be present. "
        "Non-deterministic is not ambiguous: do not demand a mechanical test "
        "for 'concise'.",
        "An entry does not encode a value from one example (a place name, a date, a person's name) as a requirement.",
        "A requirement a program could decide exactly — a field is present, a "
        "date has a format, an owner is not empty — belongs in the fields and "
        "validators, not in what_good_looks_like.",
        "Every entry in what_good_looks_like must be judgeable from the "
        "artifact's own fields. A fact that lives outside the artifact — what "
        "was actually said in the meeting, whether a correction was made, "
        "whether a decision was missed — is not an entry: the artifact does "
        "not carry that fact, so no reader of the finished object can check it. "
        "Put a mechanically checkable condition in the fields and validators, "
        "not in the list.",
    ]

    name: Annotated[
        str,
        UserLabel(phrase="what you call it", aliases="name", guard=False),
    ] = Field(
        ...,
        description="Matches ComponentSpec.name — the artifact name",
        min_length=1,
    )

    description: Annotated[
        str,
        UserLabel(phrase="what it is", aliases="description", guard=False),
    ] = Field(
        ...,
        description="What this artifact represents in the user's domain",
        min_length=1,
    )

    fields: Annotated[
        list[ComponentDomainField],
        UserLabel(phrase="what it contains", aliases="fields"),
    ] = Field(
        ...,
        description="Fields that make up this artifact, described in domain terms",
        min_length=1,
    )

    what_good_looks_like: Annotated[
        list[str],
        UserLabel(phrase="what makes it good", aliases="what good looks like"),
    ] = Field(
        ...,
        description="Holistic quality criteria for the artifact as a whole — what makes it excellent",
        min_length=1,
    )

    expert_role: Annotated[
        str,
        UserLabel(phrase="the expertise I should bring", aliases="expert role"),
    ] = Field(
        ...,
        description=(
            "The agent's domain expertise — the role the agent acts as when "
            "helping with this artifact. It may equal the owner_role or be a "
            "specialist helping the owner. Name a specific domain role, not "
            "'Assistant' or 'Helper'."
        ),
        min_length=1,
    )

    @field_validator("name")
    @classmethod
    def _name_is_a_component_name(cls, value: str) -> str:
        """A component name is a Python class name, not a display phrase.

        The model is told to keep the agreed name, and usually does. When it
        writes "Meeting Minutes" for "MeetingMinutes", the contract still
        holds: the name is the one ComponentSpec carries, and Component uses
        it as the class name.
        """
        cleaned = component_class_name(value)
        error = concrete_artifact_name_error(cleaned)
        if error:
            raise ValueError(error)
        return cleaned

    conversation_design_pattern: str | None = Field(
        default=None,
        description=(
            'Optional conversation pattern: "exploration-then-structure" for an '
            "entry-point workflow (warm open, explore, then propose structure) or "
            '"efficient-fill" for a sub-conversation (no greeting; propose and '
            "confirm efficiently). None means the default pattern."
        ),
    )

    @workflow_step(result_validator=_name_must_be_agreed)
    @classmethod
    def generate_from_chat(
        cls,
        responsibilities: Annotated[
            ComponentSpec,
            "What this component is responsible for, in the user's words",
        ],
        analysis: Annotated[
            ProcessDefinition,
            "The process this component is part of — its steps and participants",
        ],
        inputs: Annotated[
            list[Resource],
            "The workflow's inputs — the material a component may be given",
        ],
        outputs: Annotated[
            list[Deliverable],
            "What the user makes — the documents this work produces",
        ],
        interaction_context: Annotated[
            ComponentInteractionContext,
            "What the user said the assistant must prioritise, where it should "
            "offer its expertise, the tone they want, and their pain points",
        ],
    ) -> ComponentDomainSpec:
        """Derive the artifact's domain spec from the agreed responsibilities.

        This step defines the one artifact named in `responsibilities.name`. The
        the other components of the workflow have their own conversations;
        do not describe them here. The responsibilities, the process, the
        material, and what the user makes are established. Derive this
        artifact's own fields, its quality checks, and its expertise from
        them; do not ask the user to supply them.
        Keep the name exactly as given: do not reformat, split, or expand it.
        Where your domain knowledge suggests a quality criterion the user did
        not name, propose it as one concrete hypothesis and ask them to confirm
        it. Only a criterion they agree to goes in `what_good_looks_like`; code
        generation copies that list exactly.
        Use the interaction context where it bears on the artifact: what the
        user must prioritise and their pain points shape the fields and what
        good looks like; where they want the assistant's expertise, the spec
        must leave room for it.
        Do not ask the user to confirm it; return the complete spec for this
        one artifact and the framework shows it.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body


from .models.deliverable import Deliverable  # noqa: E402 — imported after the class to break the model cycle
from .models.process_definition import (  # noqa: E402 — imported after the class to break the model cycle
    ProcessDefinition,
)
from .models.resource import Resource  # noqa: E402 — imported after the class to break the model cycle
