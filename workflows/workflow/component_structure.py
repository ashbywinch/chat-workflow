# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentStructure model — Pydantic-level structural design of a generated component.

ComponentStructure captures the Pydantic model structure that will be generated
for a workflow component. It describes fields, validators, and imports needed
to produce the final Python code — without any LLM or conversation concepts.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.rendering import Renderable

from .component_domain_spec import ComponentDomainSpec
from .struct_field import StructField
from .validation_rule import ValidationRule


class ComponentStructure(Renderable):
    """Pydantic-level structural design for a generated component.

    Represents the complete Pydantic model structure that will be code-generated:
    the artifact description, base class, fields, validators, and extra imports.
    This is a pure data model — no LLM functionality.
    """

    model_config = ConfigDict(title="the shape")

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
            "Base class for the generated model: 'LLMValidated' (required — "
            "the component enforces its own domain rules)"
        ),
    )
    fields: Annotated[
        list[StructField],
        UserLabel(phrase="the fields"),
    ] = Field(
        default_factory=list,
        description="Fields that make up the generated Pydantic model",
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
        Do not ask the user to confirm it; return the structure and the framework shows it.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
