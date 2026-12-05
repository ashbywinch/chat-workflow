"""ComponentDesignSpec — assembled complete design type.

ComponentDesignSpec bundles the three design outputs (domain spec, structure,
and interaction context) into a single parameter for ComponentSourceCode.generate().
"""

from pydantic import BaseModel

from .component_domain_spec import ComponentDomainSpec
from .component_interaction_context import ComponentInteractionContext
from .component_structure import ComponentStructure

# lucidlint: ignore-file class-module ComponentDesignSpec is this module's one model; the name states its role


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
