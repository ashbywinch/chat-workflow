"""ComponentDesignSpec — assembled complete design type.

ComponentDesignSpec bundles the three design outputs (domain spec, structure,
and interaction context) into a single parameter for ComponentSourceCode.generate().
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, model_validator

from .component_domain_spec import ComponentDomainSpec
from .component_interaction_context import ComponentInteractionContext
from .component_structure import ComponentStructure

# lucidlint: ignore-file class-module ComponentDesignSpec is this module's one model; the name states its role


def parameter_name(name: str) -> str:
    """The identifier the generator gives a required input."""
    return "_".join(re.findall(r"[a-z0-9]+", name.lower()))


class ComponentDesignSpec(BaseModel):
    """Assembled complete design for a generated component.

    Combines the domain-level specification, Pydantic structure, and
    interaction context into one composite type. This is the single
    parameter passed to ComponentSourceCode.generate().
    """

    domain_spec: ComponentDomainSpec
    """Domain-level understanding of the business artifact."""

    structure: ComponentStructure
    """Pydantic model structure for the generated component."""

    interaction_context: ComponentInteractionContext
    """Domain considerations for assistant-user interaction."""

    required_inputs: list[str] = []
    """The material the component is given to start, in the user's words.

    These become the generated step's parameters: the conversation has the
    material and must not ask the user for it again.
    """

    parameter_names: list[str] = Field(default_factory=list)
    """The exact `create` parameter names, in `required_inputs` order.

    Derived once here so the generator copies them verbatim instead of
    re-deriving the snake_case and guessing at an apostrophe.
    """

    @model_validator(mode="after")
    def _fill_parameter_names(self) -> ComponentDesignSpec:
        if not self.parameter_names:
            self.parameter_names = [
                parameter_name(name) for name in self.required_inputs
            ]
        return self
