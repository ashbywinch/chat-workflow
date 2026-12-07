"""Turn a step's signature, docstring and rules into its prompt."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..file_artifact import FileOutput
from ..stepdocstring import StepDocstring
from ..stepprompt import StepPrompt
from ..workflow_step_config import WorkflowStepConfig
from .innermodel import inner_model

__all__ = ["build_prompt"]


# lucidlint: ignore long-param-list the prompt sections are independent inputs; one call site names each
def build_prompt(
    raw_func: Callable[..., Any],
    kwargs: dict[str, Any],  # lucidlint: ignore record-shape the step's kwargs are arbitrary per function
    *,
    return_type: Any,
    conversation_rules: dict[str, str],
    chat: bool,
    step_config: type[WorkflowStepConfig] = WorkflowStepConfig,
    file_output: FileOutput | None = None,
) -> str:
    """Build the step's prompt from the step, its rules and the default texts.

    The step supplies its procedure (the docstring), its parameters and the
    result model's class-level rules. The framework supplies the default step
    prompt text, the conversation checklist and the finish text; those live on
    ``step_config`` so a derived config can replace any of them without
    touching this composer.
    """
    prompt = StepPrompt(raw_func, runtime_kwargs=kwargs, return_type=return_type)
    sections: list[str] = []
    _append_section(sections, prompt.types_section())
    _append_section(sections, prompt.inputs_section())
    _append_section(sections, prompt.output_section())

    docstring = StepDocstring(raw_func, kwargs).render().strip()
    if docstring:
        sections.append(docstring)

    if file_output is not None:
        instructions = file_output.artifact_type.content_instructions
        sections.append(
            "## File output\n"
            + file_output.prompt_instructions()
            + f" The file is {file_output.artifact_type.media_type}."
            + (f"\n{instructions}" if instructions else "")
        )

    if chat:
        sections.append(step_config.PROPOSE_FROM_INPUTS_OR_ASK_AND_LISTEN)
        if conversation_rules:
            sections.append(_checklist_section(conversation_rules))
    else:
        sections.append(step_config.PRODUCE_FROM_INPUTS_WITHOUT_A_USER)

    validation_section = _validation_rules_section(return_type)
    if validation_section:
        sections.append(validation_section)

    if chat:
        sections.append(step_config.FINISH_WHEN_THE_RESULT_IS_READY)

    return "\n\n".join(sections)


def _checklist_section(rules: dict[str, str]) -> str:
    lines = ["## Conversation checklist", "Apply these to your own behaviour:"]
    for label, description in rules.items():
        lines.append(f"- **{label}**: {description}")
    return "\n".join(lines)


def _validation_rules_section(return_type: Any) -> str:
    """Put the result model's class-level validation rules in the prompt."""
    model = inner_model(return_type)
    rules = getattr(model, "_validation_rules", None)
    if not rules:
        return ""
    heading = getattr(model, "_validation_rules_heading", "Quality rules for the result")
    lines = [
        f"## {heading}",
        "These describe the finished thing. They are not a request to review, grade, or report on it.",
    ]
    lines.extend(f"- {rule}" for rule in rules)
    return "\n".join(lines)


def _append_section(sections: list[str], section: str) -> None:
    """Add a prompt section when the builder produced one."""
    if section:
        sections.append(section)
