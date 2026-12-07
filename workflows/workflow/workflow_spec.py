from __future__ import annotations

# lucidlint: ignore-file several-definitions the assembled spec and its private records are one unit
import re
import tempfile
from pathlib import Path
from typing import Annotated, Any, ClassVar, NamedTuple, override

from pydantic import Field

from chat_workflow import Session, composite_workflow_step, workflow_step
from chat_workflow.annotations import Blob, Projection
from chat_workflow.exceptions import ValidationError
from chat_workflow.mixins import BlobSyncMixin, LLMValidated
from chat_workflow.rendering import RenderContext, render_result

from .component_spec import ComponentSpec, component_class_name
from .models import Deliverable, ProcessDefinition, Resource

# Determiners and possessives do not change which party a name refers to.
_NAME_DETERMINERS = frozenset({"the", "a", "an", "my", "our", "your", "their", "his", "her", "its", "this", "that"})


def _normalise_name(name: str) -> str:
    """Compare a name without case, spacing or punctuation noise."""
    name = re.sub(r"<br\s*/?>", " ", name, flags=re.IGNORECASE)
    return re.sub(r"[\s_\-.,;:!?()/]+", " ", name.strip().casefold()).strip()


def _name_words(name: str) -> list[str]:
    """The words that identify a party, without determiners or possessives."""
    return [word for word in _normalise_name(name).split() if word not in _NAME_DETERMINERS]


def _same_step(left: str, right: str) -> bool:
    """Two phrasings name the same step when their identifying words agree."""
    a, b = set(_name_words(left)), set(_name_words(right))
    if not a or not b:
        return False
    return a == b or a <= b or b <= a


def _matches_any(value: str, candidates: list[str]) -> bool:
    """Whether a value means one of the candidates, allowing a shortened name."""
    words = set(_name_words(value))
    if not words:
        return False
    for candidate in candidates:
        if not candidate.strip():
            continue
        candidate_words = set(_name_words(candidate))
        if words == candidate_words or words <= candidate_words or candidate_words <= words:
            return True
    return False


def _input_matches(required: str, resource: Resource) -> bool:
    """Whether a component copied the material name of this workflow input exactly.

    The input is the material in ``resource.format``; ``resource.source`` is
    where it comes from — a person, role, system, or place — and is never
    itself a required input.
    """
    return _normalise_name(required) == _normalise_name(resource.format)


def _item_field(items: Any, field: str) -> list[str]:
    """Read one string field from a list of dicts or model objects."""
    values: list[str] = []
    for item in items or []:
        value = item.get(field) if isinstance(item, dict) else getattr(item, field, None)
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    return values


class PrimaryOutput(NamedTuple):
    """The output the final arrow carries, and its consumer."""

    name: str
    consumer: str


# components and outputs are the flow's two input collections; four helpers read them
def _primary_output(outputs: Any, components: Any = None) -> PrimaryOutput | None:
    """The output the final arrow should carry, and its consumer.

    A private working copy — the notes the user writes for themselves, or a
    draft they never share — is not the outcome. Prefer an output whose
    consumer is not the user and is not the producing component's owner.
    """
    pairs = [
        (name, consumer)
        for name, consumer in zip(_item_field(outputs, "name"), _item_field(outputs, "consumer"), strict=False)
    ]
    if not pairs:
        return None
    owner_roles = {_normalise_name(owner) for owner in _item_field(components, "owner_role") if owner.strip()}
    self_words = {"you", "me", "i", "user", "self", "myself"}
    for name, consumer in pairs:
        words = set(_name_words(consumer.split(":", 1)[0]))
        if words & self_words:
            continue
        if _normalise_name(consumer.split(":", 1)[0]) in owner_roles:
            continue
        return PrimaryOutput(name, consumer)
    return PrimaryOutput(*pairs[0])


def _workflow_name(outputs: Any, analysis: ProcessDefinition) -> str:
    """A deterministic workflow name: the primary artifact, then 'Workflow'."""
    primary = _primary_output(outputs)
    base = primary.name if primary else (analysis.orchestrating_component or "Business")
    base = base.strip()
    return base if base.lower().endswith("workflow") else f"{base} Workflow"


def _alias(value: str, taken: set[str]) -> str:
    """A Mermaid participant alias: one word, unique in the diagram."""
    base = "".join(character for character in value if character.isalnum())[:30]
    if not base:
        base = "Actor"
    if base[0].isdigit():
        base = "A" + base
    candidate = base
    suffix = 2
    while candidate in taken:
        candidate = f"{base}{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _message(text: str) -> str:
    """A diagram message on one readable line."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) > 90:
        clean = clean[:87].rstrip() + "..."
    return clean


def _input_target(components: list[ComponentSpec], resource: Resource) -> ComponentSpec:
    """The component that first works on an input."""
    for component in components:
        if any(_input_matches(required, resource) for required in component.required_inputs):
            return component
    return components[0]


class _Participants(NamedTuple):
    """The aliases a diagram declared, and their declaration lines."""

    components: dict[str, str]
    inputs: dict[str, str]
    consumers: dict[str, str]
    lines: list[str]


class WorkflowDesign(NamedTuple):
    """The records a workflow design is made from.

    The process, the components, the inputs and the outputs are one design
    value: coverage reads them together and the diagram is a projection of
    them. ``analysis`` is None only when the interface is rendered before the
    records are joined.
    """

    analysis: ProcessDefinition | None
    components: list[ComponentSpec]
    inputs: list[Resource]
    outputs: list[Deliverable]

    def coverage_errors(self) -> list[str]:
        """The mechanical facts about whether the design covers the work.

        These are facts a machine can decide: every step has one home, every
        input reaches a component, every output is produced, and nothing is
        invented. The LLM judge decides the architectural questions the facts
        cannot.
        """
        if not self.components:
            return ["The workflow has no components."]
        if self.analysis is None:
            return []
        return [
            *self._step_errors(),
            *self._input_errors(),
            *self._output_errors(),
            *self._consumer_errors(),
        ]

    def _step_errors(self) -> list[str]:
        """Every process step has exactly one component, and nothing is invented."""
        assert self.analysis is not None
        errors: list[str] = [
            f"The component '{component.name}' performs no step. Give it the process steps it performs."
            for component in self.components
            if not component.steps
        ]
        errors.extend(
            f"The component '{component.name}' lists the step '{step}', which is "
            "not in `analysis.steps`. Copy the step in the user's words."
            for component in self.components
            for step in component.steps
            if not any(_same_step(step, known) for known in self.analysis.steps)
        )

        for step in self.analysis.steps:
            owners = [
                component.name
                for component in self.components
                if any(_same_step(step, claimed) for claimed in component.steps)
            ]
            if not owners:
                errors.append(
                    f"The step '{step}' is not performed by any component. Add it to the component that does it."
                )
            elif len(owners) > 1:
                errors.append(
                    f"The step '{step}' is claimed by more than one component: "
                    + ", ".join(owners)
                    + ". A step has exactly one home."
                )
        return errors

    def _input_errors(self) -> list[str]:
        """Every material is copied exactly, and every entry names a material."""
        errors = [
            f"The material '{resource.format}' (from {resource.source}) is not "
            "copied into any component's `required_inputs`. Use the material "
            f"name '{resource.format}' exactly; a role or person is not an input."
            for resource in self.inputs
            if not any(
                _input_matches(required, resource)
                for component in self.components
                for required in component.required_inputs
            )
        ]
        errors.extend(
            f"The component '{component.name}' lists '{required}' in "
            "`required_inputs`, but no workflow input has that material name. "
            "Copy an input's `format` exactly; a role, person, system, or place "
            "is where the material comes from, not an input."
            for component in self.components
            for required in component.required_inputs
            if not any(_input_matches(required, resource) for resource in self.inputs)
        )
        return errors

    def _consumer_errors(self) -> list[str]:
        """Every output's consumer is a participant the work reaches."""
        assert self.analysis is not None
        return [
            f"The output '{output.name}' is for '{output.consumer}', which is "
            "not a participant the work reaches. Name a participant from the "
            "process."
            for output in self.outputs
            if output.consumer.strip()
            and not _matches_any(output.consumer, self.analysis.participants)
        ]

    def _output_errors(self) -> list[str]:
        """Every output is produced by a component."""
        return [
            f"The output '{output.name}' is not produced by any component. Name the "
            "producing component after the artifact it makes, or record it as that "
            "component's document or metric."
            for output in self.outputs
            if not any(
                _matches_any(
                    output.name,
                    [component.name, component.document, component.metric],
                )
                for component in self.components
            )
        ]

    @staticmethod
    def _declare(prefix: str, label: str, taken: set[str], lines: list[str]) -> str:
        """Declare one participant and return its alias."""
        alias = _alias(prefix + component_class_name(label), taken)
        lines.append(f'    participant {alias} as "{_message(label)}"')
        return alias

    def _declare_all(
        self,
        labels: list[str],
        prefix: str,
        taken: set[str],
        lines: list[str],
        *,
        numbered: bool = False,
    ) -> dict[str, str]:
        """Declare each label once and return ``{label: alias}``.

        A component's alias comes from its class name; an input or consumer
        gets a short numbered alias (``Input1``), because its label is a long
        phrase and the diagram only needs the label once.
        """
        aliases: dict[str, str] = {}
        for label in labels:
            if label in aliases or not label.strip():
                continue
            if numbered:
                alias = _alias(f"{prefix}{len(aliases) + 1}", taken)
                lines.append(f'    participant {alias} as "{_message(label)}"')
            else:
                alias = self._declare(prefix, label, taken, lines)
            aliases[label] = alias
        return aliases

    def _participants(self) -> _Participants:
        """Declare the components, inputs and consumers, once each."""
        taken: set[str] = set()
        lines: list[str] = []
        components = self._declare_all([component.name for component in self.components], "", taken, lines)
        inputs = self._declare_all(
            [resource.source for resource in self.inputs],
            "Input",
            taken,
            lines,
            numbered=True,
        )
        consumers = self._declare_all(
            [output.consumer for output in self.outputs],
            "Consumer",
            taken,
            lines,
            numbered=True,
        )
        return _Participants(components, inputs, consumers, lines)

    def _input_lines(self, aliases: dict[str, str], input_aliases: dict[str, str]) -> list[str]:
        """Each input handed to the component that first works on it."""
        return [
            f"    {input_aliases[resource.source]}->>"
            f"{aliases[_input_target(self.components, resource).name]}: "
            f"Provide {_message(resource.format or resource.source)}"
            for resource in self.inputs
        ]

    def _step_lines(self, aliases: dict[str, str]) -> list[str]:
        """Each component's steps, and the hand-off to the next component."""
        lines: list[str] = []
        for index, component in enumerate(self.components):
            alias = aliases[component.name]
            steps = component.steps or [
                f"Work on the {component.document.strip() or component.metric.strip() or component.name}"
            ]
            lines.extend(f"    {alias}->>{alias}: {_message(step)}" for step in steps)
            if index + 1 < len(self.components):
                following = self.components[index + 1]
                artifact = component.document.strip() or component.metric.strip() or "the work"
                lines.append(f"    {alias}->>{aliases[following.name]}: Hand off {_message(artifact)}")
        return lines

    def _outcome_lines(self, aliases: dict[str, str], consumer_aliases: dict[str, str]) -> list[str]:
        """A return flow, then the outcome sent to each output's consumer."""
        if not self.outputs or not consumer_aliases:
            return []
        lines = [
            "    opt Review or correction needed",
            f"    {next(iter(consumer_aliases.values()))}-->>{aliases[self.components[-1].name]}: Return corrections",
            "    end",
        ]
        for output in self.outputs:
            producer = next(
                (
                    component
                    for component in self.components
                    if _matches_any(
                        output.name,
                        [component.name, component.document, component.metric],
                    )
                ),
                self.components[-1],
            )
            consumer_alias = consumer_aliases.get(output.consumer)
            if consumer_alias is None:
                continue
            lines.append(f"    {aliases[producer.name]}->>{consumer_alias}: Send the final {_message(output.name)}")
        return lines

    def render_diagram(self) -> str:
        """Draw the interface as a Mermaid sequence diagram, deterministically.

        The diagram is a projection of the record, not a model-authored
        artifact: the same design always produces the same picture.
        Participants are the components, the inputs' sources and the outputs'
        consumers; a step is a message, never a participant.
        """
        participants = self._participants()
        lines = [
            "sequenceDiagram",
            *participants.lines,
            *self._input_lines(participants.components, participants.inputs),
            *self._step_lines(participants.components),
            *self._outcome_lines(participants.components, participants.consumers),
        ]
        return "\n".join(lines) + "\n"


def _coverage_message(errors: list[str]) -> str:
    """The correction the interface step reads, or an empty string."""
    if not errors:
        return ""
    return "\n".join(f"- {error}" for error in errors)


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
    return _coverage_message(design.coverage_errors()) or None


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

    @workflow_step(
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
        description="All workflow outputs with consumer, format, success criteria, and integration analysis",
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

    # The interface judged the component contract. The assembled spec judges
    # the coverage that needs all the records together.
    _validation_rules: ClassVar[list[str]] = [
        "Every step in `analysis.steps` is performed by exactly one component "
        "and appears in that component's `steps`; no step is missing, "
        "duplicated, or invented.",
        "Every input in `inputs` is required by at least one component, and "
        "every component's `required_inputs` is an input of the workflow or "
        "another component's artifact.",
        "Every output in `outputs` is produced by exactly one component, whose "
        "`document` or `metric` names it.",
        "There are no gaps: no step, input, or output is left without a home, "
        "and no component exists without work.",
    ]

    @override
    def validate_deterministic_rules(self) -> None:
        """The design must cover the records it was built from."""
        errors = WorkflowDesign(self.analysis, self.components, self.inputs, self.outputs).coverage_errors()
        if errors:
            raise ValidationError(_coverage_message(errors))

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
        return cls(
            name=_workflow_name(outputs, analysis),
            analysis=analysis,
            diagram=WorkflowDesign(analysis, components, inputs, outputs).render_diagram(),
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
                from .component import Component as ComponentModel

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
