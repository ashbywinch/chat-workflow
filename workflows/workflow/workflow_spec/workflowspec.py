"""The design-time specification of a top-level workflow: its components and
the interface they form, with the material it consumes and the documents it
produces.

`WorkflowSpec` is the assembled design of one business process, not a runtime
workflow. It orchestrates the conversations that produce its records and then
assemble() copies them into the one record.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated, ClassVar, override

from pydantic import Field

from chat_workflow import Session, composite_workflow_step
from chat_workflow.annotations import Blob, Projection
from chat_workflow.exceptions import ValidationError
from chat_workflow.mixins import BlobSyncMixin, LLMValidated

from ..component_spec import ComponentSpec
from ..models import Deliverable, ProcessDefinition, Resource
from .workflowdesign import WorkflowDesign
from .workflowinterface import WorkflowInterface


class WorkflowSpec(BlobSyncMixin, LLMValidated):
    """A workflow specification for a business process.

    Business work is a process an organization runs — handling an expense
    report, onboarding a new hire, producing meeting minutes — and each one
    has a shape worth designing before it is built. People may also use
    workflow specifications for personal tasks that follow the same shape,
    such as planning a week of meals or preparing for a trip. This record is
    the design of one such process, not a runtime workflow.
    """

    # The CLI command is named for the artifact the method creates (a
    # workflow), not for this class. The spec is an internal term.
    __cli_name__ = "workflow"

    name: str = Field(
        ...,
        description="Workflow name ending in 'Workflow'",
        min_length=1,
    )

    analysis: ProcessDefinition = Field(
        ...,
        description=("The process the workflow designs: its steps, the person in charge, and everyone involved"),
    )

    diagram: Annotated[
        str,
        Blob(".mmd"),
        Projection(),
    ] = Field(
        ...,
        description=(
            "Mermaid sequence diagram rendered deterministically from this "
            "record; it is a projection of the design, not a model-authored "
            "artifact"
        ),
        min_length=1,
    )

    inputs: list[Resource] = Field(
        ...,
        description=(
            "All workflow inputs with source, format, event-handling conditions, "
            "and validation analysis; may be empty when the workflow is started "
            "by a timer or an external event"
        ),
    )

    outputs: list[Deliverable] = Field(
        ...,
        description="All workflow outputs with consumer, format, object evaluation criteria, and integration analysis",
        min_length=1,
    )

    components: list[ComponentSpec] = Field(
        ...,
        description="Component specs required by this workflow",
        min_length=1,
    )

    trigger_conditions: str = Field(
        "",
        description=(
            "Events or conditions raised from inside the workflow step that "
            "invoke event-driven components — components called on a "
            "non-deterministic trigger rather than by deterministic control flow. "
            "Empty when every component is called deterministically. Not for "
            "external events that start the workflow."
        ),
    )

    _validation_rules: ClassVar[list[str]] = [
        "The components form one coherent end-to-end flow: each component's "
        "responsibility contributes to the workflow's outputs, no two "
        "components duplicate the same artifact kind or responsibility, and "
        "their order follows the process in `analysis.steps`.",
        "`trigger_conditions` is empty when every component is called "
        "deterministically. When present, it names only events or conditions "
        "raised inside the workflow's steps that start an event-driven "
        "component, in the user's terms; it does not describe external "
        "triggers, normal control flow, or a trigger no step raises.",
        "The workflow and component names, purposes, and scopes use the "
        "terminology of `analysis`, `inputs`, and `outputs`; they do not "
        "introduce implementation vocabulary or rename the artifacts the "
        "process already established.",
    ]

    @override
    def validate_deterministic_rules(self) -> None:
        """The design must cover the records it was built from."""
        design = WorkflowDesign(self.analysis, self.components, self.inputs, self.outputs)
        errors = design.coverage_errors()
        if errors:
            raise ValidationError(design.coverage_message(errors))

    @classmethod
    def assemble(
        cls,
        *,
        analysis: ProcessDefinition,
        components: list[ComponentSpec],
        inputs: list[Resource],
        outputs: list[Deliverable],
    ) -> WorkflowSpec:
        """The spec from the records the pipeline already produced.

        Every field is copied from the step that owns it; the diagram is
        rendered from them. The composite only assembles — it has no prompt,
        no confirmation and no validation of its own.
        """
        design = WorkflowDesign(analysis, components, inputs, outputs)
        return cls(
            name=design.workflow_name(),
            analysis=analysis,
            diagram=design.render_diagram(),
            inputs=list(inputs),
            outputs=list(outputs),
            components=list(components),
        )

    @composite_workflow_step
    @classmethod
    def create(
        cls,
        process_description: str = "",
        *,
        session: Session,
        existing_components: list[str] | None = None,
        output_dir: Path | None = None,
    ) -> WorkflowSpec:
        """Create a complete workflow artifact through conversation.

        Orchestrates: process analysis, input and output identification, the
        interface conversation, deterministic assembly, and component creation.

        ``output_dir`` is the parent directory for generated component files;
        defaults to ``workflows/<component name>/`` under the current directory.
        """
        analysis = ProcessDefinition.generate_from_chat(
            session=session,
            process_description=process_description,
        )

        outputs = Deliverable.generate_from_chat(analysis=analysis, session=session)

        inputs = Resource.generate_from_chat(deliverables=outputs, session=session)

        interface = WorkflowInterface.design_from_chat(
            analysis=analysis,
            inputs=inputs,
            outputs=outputs,
            existing_components=existing_components or [],
            session=session,
        )

        workflow = cls.assemble(
            analysis=analysis,
            components=interface.components,
            inputs=inputs,
            outputs=outputs,
        )
        workflow.materialize_blobs(output_dir or Path(tempfile.mkdtemp(prefix="workflow_")))

        for req in workflow.components:
            try:
                # lucidlint: ignore inline-import component imports this module; deferring breaks the cycle
                from ..component import Component as ComponentModel

                ComponentModel.create(
                    requirements=req,
                    analysis=analysis,
                    inputs=inputs,
                    outputs=outputs,
                    session=session,
                    output_dir=output_dir,
                )
            # lucidlint: ignore swallow one component failing is reported and the run continues
            except Exception as e:
                session.say(f"Failed to create {req.name}: {e}")

        return workflow
