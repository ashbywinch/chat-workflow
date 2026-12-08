from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field, model_validator

from chat_workflow import composite_workflow_step
from chat_workflow.exceptions import ValidationError
from chat_workflow.mixins import LLMValidated
from chat_workflow.session import Session

from . import ComponentSourceCode
from .component_domain_spec import ComponentDomainSpec
from .component_interaction_context import ComponentInteractionContext
from .component_spec import ComponentSpec
from .component_structure import ComponentStructure
from .design_spec import ComponentDesignSpec, parameter_name
from .models.deliverable import Deliverable
from .models.process_definition import ProcessDefinition
from .models.resource import Resource


def _check_generated_inputs(code: str, requirements: ComponentSpec) -> None:
    """The generated create step must take the component's declared inputs.

    The inputs are the one part of the specification the code can silently
    drop: the schema describes the artifact, not the material it is made from.
    """
    expected = [parameter_name(name) for name in requirements.required_inputs]
    tree = ast.parse(code)
    actual: list[str] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for child in node.body:
            if isinstance(child, ast.FunctionDef) and child.name == "create":
                actual = [arg.arg for arg in child.args.args if arg.arg != "cls"]
    if actual is None:
        raise ValidationError("The generated component has no create method.")
    if actual != expected:
        raise ValidationError(
            "The generated create method does not take the component's inputs: "
            f"expected {expected}, got {actual}. Each entry in "
            "`required_inputs` is one parameter."
        )


def _generated_code(
    design_spec: ComponentDesignSpec,
    session: Session,
    source: Any = ComponentSourceCode,
    *,
    output_path: Path,
) -> Any:
    return source.generate(
        design_spec=design_spec,
        session=session,
        output_path=output_path,
    )


class Component(LLMValidated):
    """A generated component written to disk.

    Represents a business artifact and the set of workflow steps that create
    or update it. The Component's create() method calls
    ComponentSourceCode.generate() to produce the code, then verifies, writes,
    and validates the result.
    """

    _validation_rules: ClassVar[list[str]] = [
        "The purpose field clearly describes the domain concept the component "
        "represents, in a way that an LLM could use to understand what instances "
        "of this component mean — what it represents and why it exists — not "
        "only what it stores. A purpose that only names where the data is kept "
        "or which fields it has fails, even if it says it does nothing else.",
        "The name is a noun — it names a concrete artifact (e.g. 'Invoice', "
        "'MeetingMinutes'), not an action (e.g. 'GenerateInvoice') or an "
        "abstract activity ('Approval', 'Distribution', 'Review').",
        "The expert_role is the agent's domain expertise — the role the agent "
        "acts as when helping with this artifact. It may equal or differ from "
        "the owner_role; it is not a generic role ('MinutesDraft Expert' is "
        "vague; 'Meeting Minutes Administrator' is better). A role the user or "
        "the work itself names is accepted as written ('Note-taker', 'Scrum "
        "Master', 'Team Lead'); do not demand a fancier title.",
        "The owner_role is the capacity the artifact belongs to — the role "
        "whose job includes it, which may be the user. When the user does the "
        "work end to end, their own answer ('me', 'I', 'myself') is the "
        "capacity and is accepted; do not demand a job title. 'Owner' only "
        "when the artifact is the owner's own work; not the person who "
        "supplies the input unless they are accountable. A role named for what "
        "the person does in this work is a capacity ('Note-taker', 'Reviewer', "
        "'Coordinator'), not a task description.",
        # Tier 1 — Core Structural Integrity
        "Single Artifact Type Rule: The component owns exactly one artifact — "
        "the set of data members of the model it defines. The purpose must "
        "describe that one artifact concept, and its methods may create, "
        "update, review, or send it: those are operations on the same "
        "artifact, not additional artifacts. "
        "BAD: 'Invoice processing pipeline with integrated timesheet management' "
        "(two artifact types: invoices and timesheets). "
        "GOOD: 'Processes customer invoices through their complete lifecycle'.",
        "Single Responsibility: The purpose states this component's own "
        "responsibility, not a bundle of subcomponents, existing or latent. "
        "It describes the one artifact the component owns and the operations "
        "it performs on it. Work it delegates to other components that own "
        "their own artifacts is allowed in the purpose, but must not be "
        "restated as its own work. A piece of work that is itself an artifact — a "
        "section with its own content, audience, or quality criteria (a "
        "strategy section, a financial projection), a separate record or "
        "deliverable, or unrelated technical work such as parsing or file "
        "handling — is a latent subcomponent and does not belong here. "
        "BAD: 'Business plan: market analysis, financials, operations, and "
        "file parsing' (four subcomponents in one component). "
        "GOOD: 'The business plan document: a coherent plan assembled from "
        "components that each own one section'.",
        "No Multiple Artifact Creation: The component owns exactly one primary "
        "artifact type. Creating and updating that artifact, or recording "
        "several of its operations, is still one artifact. The purpose must "
        "not imply ownership of multiple distinct business artifacts. "
        "BAD: 'Creates customer invoices generates monthly reports produces "
        "analytics dashboards' (three distinct artifacts). "
        "GOOD: 'Creates and updates customer invoices from start to finish'.",
        "Clear Boundaries: The purpose must clearly define what is inside and "
        "outside the component's responsibility. Another LLM should be able to "
        "use the purpose to decide if a given concern belongs here. "
        "BAD: 'Handles everything related to the business operations of the "
        "company' (no clear boundary). "
        "GOOD: 'Creates customer invoices from submission through final "
        "distribution' (clear start and end).",
        "Encapsulation: The component's fields and methods must all relate to "
        "the same domain concept. The purpose must not mix unrelated concerns. "
        "BAD: 'Manages user authentication database backups email notifications' "
        "(three unrelated domains). "
        "GOOD: 'Creates customer invoices from submission through final "
        "distribution' (single domain).",
        "Cohesion: All functionality described in the purpose must serve the "
        "same primary artifact. The purpose must not describe orphaned "
        "functionality that belongs to a different domain. "
        "BAD: 'Handles email notifications performs database maintenance' "
        "(functionality serves no common artifact). "
        "GOOD: 'Creates customer invoices from submission through final "
        "distribution' (all serves invoice artifact).",
    ]

    name: str = Field(
        ...,
        description="Component name (primary artifact, noun-based)",
        min_length=1,
    )

    purpose: str = Field(
        ...,
        description=(
            "This component's own atomic responsibility — what the component "
            "itself does, with no subcomponents, existing or latent"
        ),
        min_length=1,
    )

    owner_role: str = Field(
        ...,
        description=(
            "The capacity the artifact belongs to — the role whose job "
            "includes it. It may be the user. 'Owner' only when the artifact "
            "is the owner's own work."
        ),
        min_length=1,
    )

    code_path: Path = Field(
        ...,
        description="Path to the generated Python file on disk",
    )

    model_class: str = Field(
        ...,
        description="Name of the Pydantic model class defined in the generated file",
        min_length=1,
    )

    expert_role: str = Field(
        ...,
        description=(
            "The agent's domain expertise — the role the agent acts as when "
            "helping with this component; may equal owner_role"
        ),
        min_length=1,
    )

    document: str = Field(
        "",
        description=(
            "The kind of document the component produces; empty when it is "
            "responsible for a metric. Exactly one of document and metric is "
            "filled."
        ),
    )

    metric: str = Field(
        "",
        description=(
            "The metric the component is responsible for; empty when it "
            "produces a document. Exactly one of document and metric is "
            "filled."
        ),
    )

    execution_complexity: Literal["simple", "complex"] = Field(
        default="simple",
        description="simple or complex — indicates implementation effort",
    )

    @model_validator(mode="after")
    def _exactly_one_output(self) -> Component:
        """A component produces a document or owns a metric, exactly one."""
        if bool(self.document.strip()) == bool(self.metric.strip()):
            raise ValueError(
                "A component produces a document or is responsible for a "
                "metric; fill exactly one of 'document' and 'metric'."
            )
        return self

    @model_validator(mode="after")
    def _check_single_responsibility(self) -> Component:
        """Enforce single responsibility: purpose must not contain 'also'.

        This is a fast programmatic heuristic that catches obvious violations.
        Deeper semantic checks are handled by _validation_rules (LLM-judged).

        Note: We do NOT check for 'and' here because it's commonly used in
        natural language descriptions of a single responsibility (e.g.,
        'including discussions, decisions, and action items'). The LLM-judged
        _validation_rules handle the semantic check for multiple responsibilities.
        """
        purpose_lower = self.purpose.lower()
        if re.search(r"\balso\b", purpose_lower):
            raise ValueError(
                f"Purpose must describe a single responsibility — remove conjunctions like 'also': '{self.purpose}'"
            )
        return self

    @composite_workflow_step
    @classmethod
    # lucidlint: ignore long-param-list the factories are injection seams
    def create(
        cls,
        requirements: ComponentSpec,
        analysis: ProcessDefinition,
        inputs: list[Resource],
        outputs: list[Deliverable],
        *,
        session: Session,
        output_dir: Path | None = None,
        domain_spec: Any = ComponentDomainSpec,
        structure: Any = ComponentStructure,
        interaction: Any = ComponentInteractionContext,
        source: Any = ComponentSourceCode,
        cwd: Path | None = None,
    ) -> Component:
        """Create ONE business component.

        Gather the interaction context, design the domain and structure from
        it, generate the source code, and write it to disk.

        Args:
            requirements: The component requirements or responsibilities
            analysis: The process the component belongs to — its steps and
                participants
            inputs: The workflow's inputs — the material a component may be given
            outputs: What the user makes — the documents a component may produce
            session: The chat-workflow session
            output_dir: Directory to write the component file. Defaults to
                current working directory / "workflows" / {name} /
        """
        interaction_context = interaction.generate_from_chat(
            requirements=requirements,
            analysis=analysis,
            outputs=outputs,
            session=session,
        )

        domain_spec = domain_spec.generate_from_chat(
            responsibilities=requirements,
            analysis=analysis,
            inputs=inputs,
            outputs=outputs,
            interaction_context=interaction_context,
            session=session,
        )

        structure = structure.generate_from_chat(
            domain_spec=domain_spec,
            interaction_context=interaction_context,
            session=session,
        )

        design_spec = ComponentDesignSpec(
            domain_spec=domain_spec,
            structure=structure,
            interaction_context=interaction_context,
            required_inputs=list(requirements.required_inputs),
        )

        if output_dir is None:
            output_dir = (cwd or Path.cwd()) / "workflows" / domain_spec.name.lower()
        output_dir.mkdir(parents=True, exist_ok=True)
        code_path = output_dir / f"{domain_spec.name.lower()}.py"

        generated = _generated_code(design_spec, session, source, output_path=code_path)
        _check_generated_inputs(generated.code, requirements)

        return cls(
            # The user's name for the artifact, not the class identifier:
            # turning it into a valid class name must not rename the component.
            name=requirements.name,
            # The component's own responsibility comes from the contract, not
            # from the artifact description the structure step refines for the
            # generated model: the contract states what is inside and outside
            # this component, which is what the purpose rules judge.
            purpose=requirements.scope_description,
            code_path=generated.path,
            model_class=domain_spec.name,
            owner_role=requirements.owner_role,
            expert_role=domain_spec.expert_role,
            document=requirements.document,
            metric=requirements.metric,
        )
