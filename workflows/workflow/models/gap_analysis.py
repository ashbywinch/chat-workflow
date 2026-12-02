from __future__ import annotations

from typing import Annotated, ClassVar, override

from pydantic import Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import Renderable, RenderContext

from .process_definition import ProcessDefinition

# lucidlint: ignore-file class-module the gap records are one closely related family and change together


class IntegrationGap(Renderable):
    """Where one step passes to the next and the connection is unclear."""

    between: str
    description: str

    @override
    def render(self, context: RenderContext) -> str:
        return f"Between {self.between}: {self.description}"


class OwnershipGap(Renderable):
    """An activity that lacks clear ownership."""

    activity: str
    reason: str

    @override
    def render(self, context: RenderContext) -> str:
        return f"{self.activity} — no one is in charge: {self.reason}"


class GapAnalysis(LLMValidated):
    """Analysis of missing elements, gaps, and recommendations."""

    _validation_rules: ClassVar[list[str]] = [
        "Where something is missing, it names a specific domain concept from "
        "the user's work, not a generic label (e.g. 'InvoiceManager', not "
        "'missing component'). When nothing is missing, the lists are empty and "
        "that is valid.",
        "The next steps, when there are gaps, are concrete and actionable, not "
        "vague suggestions (e.g. 'Create an InvoiceManager component with its "
        "inputs and outputs', not 'address the gap'). When nothing is missing, the "
        "recommendations list is empty and that is valid.",
    ]

    missing_components: Annotated[
        list[str],
        UserLabel(phrase="what is missing", aliases="missing components"),
    ] = Field(
        default_factory=list,
        description="Components of the work that are named but not yet designed",
        min_length=0,
    )
    missing_steps: Annotated[
        list[str],
        UserLabel(phrase="steps that are not written down", aliases="missing steps"),
    ] = Field(
        default_factory=list,
        description="Steps that are referred to but not described",
        min_length=0,
    )
    integration_gaps: Annotated[
        list[IntegrationGap],
        UserLabel(phrase="connections between steps", aliases="integration gaps"),
    ] = Field(
        default_factory=list,
        description="Where one component passes work to another and the connection is unclear",
    )
    organizational_gaps: Annotated[
        list[OwnershipGap],
        UserLabel(phrase="work with no one in charge", aliases="organizational gaps"),
    ] = Field(
        default_factory=list,
        description="Work that no one has taken responsibility for",
    )
    recommendations: Annotated[
        list[str],
        UserLabel(phrase="what to do next", aliases="recommendations"),
    ] = Field(
        default_factory=list,
        description="Concrete next steps that address each gap",
        min_length=0,
    )

    @atomic_workflow_step
    @classmethod
    def generate_from_chat(
        cls,
        components: Annotated[list, "The components identified so far"],
        analysis: Annotated[
            ProcessDefinition,
            "What the person has told you about how their work happens",
        ],
        existing_components: Annotated[
            list[str] | None, "Names of components that already exist"
        ] = None,
    ) -> GapAnalysis:
        """You help someone spot what is missing from their work.

        Say in one sentence what you are checking. Report only what is missing,
        one gap at a time, and ask the user to confirm each one. Watch for two
        answers: if they say a gap is not real, drop it; if they correct or add
        one, use their words. When they confirm — or when nothing is missing —
        say so in one sentence and return; do not ask about new components of
        the work.

        The components and the picture are already given. Do not introduce
        them, restate them, or read them back — the user gave you that. Compare
        the steps with the components yourself, name the first gap, and ask the
        user to confirm it. If the user starts getting off the topic of the
        session, gently guide them back to the work you are checking. Report
        only what is missing. If nothing is missing, return empty lists,
        including recommendations.

        Check every step in the work against the components. A step that acts
        on a thing an existing component already produces — reviewing,
        approving, sending the same document — is a step of that component, not
        something missing and not a new component. Something is missing only
        when a step produces its own thing (a distinct written record) that no
        component produces. Name the missing component after that thing (for
        example a "Distribution Record" for a send that keeps its own note),
        not after the step. Also check where one step passes to the next, and
        which ideas they mentioned have no component or step.

        Converge rather than exploring further; once the missing components
        are named, do not keep asking about new components of the work. The user
        may believe nothing is missing; your job is to report what the work and
        the components actually show. Sending is its own component only when it
        keeps its own written record of what went out; otherwise it is a step
        of the component that produces the thing. Parsing and file handling are
        technical work: give them their own component only if they produce
        their own record.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
