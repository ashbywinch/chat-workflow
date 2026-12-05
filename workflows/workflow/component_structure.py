# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentStructure model — Pydantic-level structural design of a generated component.

ComponentStructure captures the Pydantic model structure that will be generated
for a workflow component. It describes fields, validators, and imports needed
to produce the final Python code — without any LLM or conversation concepts.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.rendering import Renderable

from .component_domain_spec import ComponentDomainSpec
from .component_interaction_context import ComponentInteractionContext
from .struct_field import StructField
from .validation_rule import ValidationRule


class ComponentStructure(Renderable):
    """Pydantic-level structural design for a generated component.

    Represents the complete Pydantic model structure that will be code-generated:
    the artifact description, base class, fields, validators, nested records,
    and extra imports. This is a pure data model — no LLM functionality.
    """

    model_config = ConfigDict(title="the shape")

    name: str = Field(
        "",
        description=(
            "The Python class name for a nested record; empty for the top-level "
            "artifact, whose name comes from the domain spec"
        ),
    )
    description: Annotated[
        str,
        UserLabel(phrase="what it is"),
    ] = Field(
        ...,
        description="Refined artifact description for the generated model",
        min_length=1,
    )
    base_class: str = Field(
        "LLMValidated",
        description=(
            "Base class for the generated model: 'LLMValidated' for the "
            "artifact (required — it enforces its own domain rules); "
            "'BaseModel' for a nested record"
        ),
    )
    fields: Annotated[
        list[StructField],
        UserLabel(phrase="the fields"),
    ] = Field(
        default_factory=list,
        description="Fields that make up the generated Pydantic model",
    )
    nested_models: Annotated[
        list[ComponentStructure],
        UserLabel(phrase="the nested records"),
    ] = Field(
        default_factory=list,
        description=(
            "Record shapes a field references by name (for example an "
            "ActionItem with a task, an owner and a due date). Each has its "
            "own name, description, fields and validators."
        ),
    )
    model_validators: Annotated[
        list[ValidationRule],
        UserLabel(phrase="the rules"),
    ] = Field(
        default_factory=list,
        description="Validation rules for the generated model",
    )
    extra_imports: list[str] = Field(
        default_factory=list,
        description="Additional Python imports needed by the generated code",
    )

    @model_validator(mode="after")
    def _nested_models_are_named(self) -> ComponentStructure:
        """A nested record is referenced by name, so the name is the contract."""
        names = [model.name.strip() for model in self.nested_models]
        if any(not name for name in names):
            raise ValueError(
                "Every nested record needs a name; a field references it by "
                "that name in `type_expr`."
            )
        if len(names) != len(set(names)):
            raise ValueError("Nested record names must be unique.")
        return self

    @atomic_workflow_step
    @classmethod
    def generate_from_chat(
        cls,
        domain_spec: Annotated[
            ComponentDomainSpec,
            (
                "The domain specification — what the artifact means in the user's"
                " world, its fields, and what makes it excellent"
            ),
        ],
        interaction_context: Annotated[
            ComponentInteractionContext | None,
            "What the user said the assistant must prioritise, where it should "
            "offer its expertise, the tone they want, and their pain points",
        ] = None,
    ) -> ComponentStructure:
        """Derive the structure from the domain spec.

        The domain spec already lists the fields and the type hints. Derive the complete ComponentStructure yourself; do not
        ask the user to supply it. For each field, copy its `field_type_hint` and `field_description` from the domain spec into the
        structure field; those are the user's own words for the type and its meaning. Then choose the Python type and any
        structurally enforceable rule. Translate
        the business
        language into the technical structure silently. For dates, use a str with an ISO format or a pre-validator; never a
        date/datetime field. Include a validator for every rule a field can enforce structurally; return an empty list only
        when nothing is structurally enforceable. Do not define a second independent artifact.

        If a field is a record with its own fields — an action item with a
        task, an owner and a due date, or an agenda topic with a title and
        notes — define that record in `nested_models`: give it a `name`, a
        one-sentence `description`, `base_class="BaseModel"`, and its own
        fields and validators. Reference it by name in the parent field's
        `type_expr` (for example `list[ActionItem]`). Do not use `list[dict]`
        for a record, and do not reference a model that is not defined here.
        Nested records are value objects, not independent artifacts; leave the
        top-level `name` empty, because the artifact's name comes from the
        domain spec.

        Use the interaction context where it names a preference: a priority or
        pain point that can be enforced by the structure becomes a constraint or
        a default, not a comment.
        Do not ask the user to confirm it; return the structure and the framework shows it.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
