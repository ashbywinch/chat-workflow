# ruff: noqa: E501 — LLM prompt docstrings contain long example dialogue lines
"""ComponentInteractionContext — the user's context for the assistant we're building."""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field

from chat_workflow import atomic_workflow_step
from chat_workflow.annotations import UserLabel
from chat_workflow.rendering import Renderable

from .component_spec import ComponentSpec
from .models.deliverable import Deliverable
from .models.process_definition import ProcessDefinition


class ComponentInteractionContext(Renderable):
    """The context the user gave about their needs.

    It frames the conversations the component will have.
    """

    model_config = ConfigDict(title="the user's context")

    must_prioritize: Annotated[
        list[str],
        UserLabel(
            phrase=(
                "What are the most important things for us to think about as "
                "we design this assistant?"
            ),
            aliases="must prioritize",
        ),
    ] = Field(
        ...,
        description="What we must prioritise as we build the component.",
    )
    auto_suggest: Annotated[
        list[str],
        UserLabel(
            phrase=(
                "Where will it be most helpful for the assistant we're "
                "building to use its expertise?"
            ),
            aliases="auto suggest",
        ),
    ] = Field(
        ...,
        description=(
            "The things it is clear the user does not know, which the "
            "assistant we're building should help with; the user may not know "
            "what they do not know."
        ),
    )
    tone_preference: Annotated[
        str | None,
        UserLabel(
            phrase=(
                "Any preferences you have about the tone or approach of the "
                "assistant we're building when it helps you"
            ),
            aliases="tone preference",
        ),
    ] = Field(
        default=None,
        description=(
            "The tone or approach the user wants from the assistant we're "
            "building when it helps them. Empty means no preference."
        ),
    )
    user_pain_points: Annotated[
        list[str],
        UserLabel(
            phrase=(
                "What is particularly painful or difficult with your "
                "current process"
            ),
            aliases="user pain points",
        ),
    ] = Field(
        ...,
        description=(
            "What is particularly painful or difficult in the user's current "
            "process."
        ),
    )


    @atomic_workflow_step(
        conversation_validation_rules=[
            (
                "No process interview",
                "The agent does not interview the user about their existing "
                "tools, format or workflow.",
            ),
            (
                "Thinking partner, not a form",
                "It treats the user as a person to think with, not a form to "
                "fill: it does not interrogate them field by field. A follow-up "
                "question on the point under discussion is fine; the failure is "
                "an unrelated open question that ignores the user's last "
                "message.",
            ),
        ]
    )
    @classmethod
    def generate_from_chat(
        cls,
        requirements: Annotated[
            ComponentSpec,
            (
                "The component requirements — the artifact this assistant helps"
                " the user create, its purpose, its scope, and who owns it"
            ),
        ],
        analysis: Annotated[
            ProcessDefinition,
            "The process this component is part of — its steps and participants",
        ],
        outputs: Annotated[
            list[Deliverable],
            "What the user makes — the documents this work produces",
        ],
    ) -> ComponentInteractionContext:
        """We are designing an AI assistant that will help the user create the
        artifact described in `requirements`, inside the process described in
        `analysis`.

        Gather context about the user's needs, to provide a high level frame
        around the work this assistant will do. The answers shape the design
        that follows: what the artifact must prioritise, where the assistant
        should offer its expertise, the tone it should take, and the pain
        points it should relieve.

        Start with an unstructured conversation about the high level context
        of their immediate need for help with this task. Don't get derailed
        into the exact details of their existing process - that's not your
        job. Let them explain their problem, guiding them back on topic if
        necessary. Only once they have finished explaining, ask any deeper
        questions you need to generate the output object.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
