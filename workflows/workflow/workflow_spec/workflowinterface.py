"""The workflow interface: its components and the steps each performs.

`WorkflowInterface` is the value the interface conversation creates — the
workflow owner's contract with each component.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, override

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import RenderContext, render_result

from ..component_spec import ComponentSpec
from ..models import Deliverable, ProcessDefinition, Resource
from .workflowdesign import WorkflowDesign


def _interface_covers_the_work(
    result: WorkflowInterface,
    step_inputs: dict[str, Any],  # lucidlint: ignore record-shape the step's inputs are its parameters
) -> str | None:
    """The deterministic check the interface step's result must pass.

    A rejected result is a framework correction the model reads in its own
    conversation; the coverage facts are the ones a model repeatedly gets
    wrong on a large object, so they are not left to a retry.
    """
    analysis = step_inputs.get("analysis")
    inputs = step_inputs.get("inputs") or []
    outputs = step_inputs.get("outputs") or []
    if not isinstance(analysis, ProcessDefinition):
        return None
    design = WorkflowDesign(analysis, result.components, list(inputs), list(outputs))
    return design.coverage_message(design.coverage_errors()) or None


class WorkflowInterface(LLMValidated):
    """The workflow's interface: its components and the steps each performs.

    This is the value the interface conversation creates. It is the workflow
    owner's contract with each component: name, purpose, scope, owner, inputs,
    output and steps. The component owns its implementation; it does not change
    this contract.
    """

    components: list[ComponentSpec] = Field(
        ...,
        description=(
            "The components of the workflow — one artifact kind (noun) each — and the steps (verbs) each performs"
        ),
        min_length=1,
    )

    # The rules the interface conversation is judged on. They are the
    # component contract's own rules plus the separation rule across the set.
    # The coverage rules that need the process, inputs and outputs live on
    # WorkflowSpec, where the assembled record carries them; here they are
    # enforced deterministically before the user sees the result.
    _validation_rules: ClassVar[list[str]] = [
        *ComponentSpec.contract_rules(),
        "The components separate concerns: no two components own the same "
        "artifact kind or perform the same step, and the handoffs between them "
        "form a coherent flow.",
    ]

    @override
    def render(self, context: RenderContext) -> str:
        """Show the components and the flow they make, for one approval."""
        body = "\n\n".join(render_result(component, context) for component in self.components)
        flow = WorkflowDesign(None, self.components, [], []).render_diagram().strip()
        return f"{body}\n\nThe flow:\n{flow}"

    @atomic_workflow_step(
        chat_on_retry=True,
        result_validator=_interface_covers_the_work,
    )
    @classmethod
    def design_from_chat(
        cls,
        analysis: Annotated[
            ProcessDefinition,
            "What the person told you about how their work happens",
        ],
        inputs: Annotated[
            list[Resource],
            "The material the person already has",
        ],
        outputs: Annotated[
            list[Deliverable],
            "What the person makes and who receives it",
        ],
        existing_components: Annotated[
            list[str] | None,
            "Components already identified; include them and add any that are missing",
        ] = None,
    ) -> WorkflowInterface:
        """Propose the workflow's interface: the components and the steps each performs.

        The process, its steps, the material the person already has, and what
        they make are established. Do not re-ask for them or read them back.
        A component is a domain noun — one artifact kind the person names,
        keeps, and can point at — not a nouned verb or an agent noun such as
        'Emailer', 'Sender', or 'Manager'. A step is a verb — something done to
        that artifact. Group the steps in `analysis.steps` into the components
        that own the artifact each step acts on. A step such as emailing,
        sending, reviewing, approving, publishing, filing, or updating belongs
        to the component that owns the artifact, not to a new component. A new
        component exists only when the work produces a distinct artifact kind
        with its own name, audience, or record. Account for every step in
        `analysis.steps`; the framework checks the coverage before showing the
        result.

        Propose the components one at a time and let the person confirm or
        correct each one. For each component give its name, its purpose, its
        scope, who it belongs to, the material names it needs (copied exactly
        from each input's `format`, never the role it comes from), the document
        or metric it produces, and the steps it performs. Name each component
        after the artifact it makes, not after the activity: 'Minutes Draft',
        not 'Review'. A component that produces an output in `outputs` is named
        after that output.

        Say in one sentence what you are doing. Propose the first component as
        a draft for the person to react to. When they agree, return the complete
        interface; the framework shows the whole interface and its flow and asks
        them to accept it. If they reject it, change what they name and return
        it again, or ask the one question you still need.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
