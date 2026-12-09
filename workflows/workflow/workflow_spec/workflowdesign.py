"""The workflow design: the records, their coverage rules, and the diagram.

`WorkflowDesign` is one design value — the process, the components, the inputs
and the outputs read together. Its coverage rules are the mechanical facts a
machine can decide; the diagram is a projection of the record.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from ..component_spec import ComponentSpec, component_class_name
from ..models import Deliverable, ProcessDefinition, Resource
from .participants import Participants
from .primaryoutput import PrimaryOutput

# Determiners and possessives do not change which party a name refers to.
_NAME_DETERMINERS = frozenset({"the", "a", "an", "my", "our", "your", "their", "his", "her", "its", "this", "that"})


def _normalise_name(name: str) -> str:
    """Compare a name without case, spacing or punctuation noise."""
    name = re.sub(r"<br\s*/?>", " ", name, flags=re.IGNORECASE)
    return re.sub(r"[\s_\-.,;:!?()/]+", " ", name.strip().casefold()).strip()


def _name_words(name: str) -> list[str]:
    """The words that identify a party, without determiners or possessives."""
    return [word for word in _normalise_name(name).split() if word not in _NAME_DETERMINERS]


def _same_words(first: set[str], second: set[str]) -> bool:
    """Two word sets name the same party when either contains the other."""
    return first == second or first <= second or second <= first


def _same_step(left: str, right: str) -> bool:
    """Two phrasings name the same step when their identifying words agree."""
    a, b = set(_name_words(left)), set(_name_words(right))
    if not a or not b:
        return False
    return _same_words(a, b)


def _matches_any(value: str, candidates: list[str]) -> bool:
    """Whether a value means one of the candidates, allowing a shortened name."""
    words = set(_name_words(value))
    if not words:
        return False
    for candidate in candidates:
        if not candidate.strip():
            continue
        if _same_words(words, set(_name_words(candidate))):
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

    def workflow_name(self) -> str:
        """A deterministic workflow name: the primary artifact, then 'Workflow'."""
        assert self.analysis is not None
        return _workflow_name(self.outputs, self.analysis)

    @staticmethod
    def coverage_message(errors: list[str]) -> str:
        """The correction an interface step reads, or an empty string."""
        if not errors:
            return ""
        return "\n".join(f"- {error}" for error in errors)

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

    def _participants(self) -> Participants:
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
        return Participants(components, inputs, consumers, lines)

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
