"""Turn a step's signature, docstring and rules into its prompt."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Annotated, Any, get_args, get_origin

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

    The step supplies its procedure (the docstring) or, when it has none, the
    default prompt from ``step_config``. A chat-off step also gets the no-user
    statement, whatever its procedure.
    """
    prompt = StepPrompt(raw_func, runtime_kwargs=kwargs)
    sections: list[str] = []
    _append_section(sections, prompt.types_section())
    _append_section(sections, prompt.inputs_section())

    docstring = StepDocstring(raw_func, kwargs).render().strip()
    if docstring:
        sections.append(docstring)
    elif chat:
        sections.append(step_config.DEFAULT_PROMPT)

    # Chat on/off says whether a user exists, not where the procedure comes
    # from: a chat-off step gets this statement even when it has a docstring.
    if not chat:
        sections.append(step_config.NO_USER_PROMPT)

    if file_output is not None:
        instructions = file_output.artifact_type.content_instructions
        sections.append(
            "## File output\n"
            + file_output.prompt_instructions()
            + f" The file is {file_output.artifact_type.media_type}."
            + (f"\n{instructions}" if instructions else "")
        )

    if chat and conversation_rules:
        sections.append(_checklist_section(conversation_rules))

    validation_section = _validation_rules_section(return_type)
    if validation_section:
        sections.append(validation_section)

    return "\n\n".join(sections)


def _checklist_section(rules: dict[str, str]) -> str:
    lines = [
        "## Conversation checklist",
        "Use this checklist on each turn to verify that you're following the instructions",
    ]
    for label, description in rules.items():
        lines.append(f"- **{label}**: {description}")
    return "\n".join(lines)


def _validation_rules_section(return_type: Any) -> str:
    """The result model's judged rules, including its nested models' rules."""
    model = inner_model(return_type)
    rules = _collect_judged_rules(model)
    if not rules:
        return ""
    heading = getattr(model, "_validation_rules_heading", "Quality rules for the result")
    description = (inspect.getdoc(model) or "").split("\n\n", 1)[0].replace("\n", " ").strip()
    identity = f"The result: `{StepPrompt.format_type_reference(return_type)}`"
    if description:
        identity += f" — {description}"
    lines = [
        f"## {heading}",
        identity,
        "These describe the finished thing. They are not a request to review, grade, or report on it.",
    ]
    lines.extend(f"- {rule}" for rule in rules)
    return "\n".join(lines)


def _collect_judged_rules(
    model: Any,
    path: str = "",
    seen: set[type] | None = None,
) -> list[str]:
    """Class-level judged rules for a model and its nested models.

    Per-field ``Validation`` rules are already in the output tool's schema:
    the mixin appends them to the field description Pydantic serialises. Only
    the class-level rules — which a Pydantic schema cannot carry — are added
    here, and nested models' class rules with them.
    """
    if not isinstance(model, type) or not hasattr(model, "model_fields"):
        return []
    seen = seen or set()
    if model in seen:
        return []
    seen.add(model)

    prefix = f"{path}." if path else ""
    model_rules = [
        f"[{path}] {rule}" if path else rule
        for rule in getattr(model, "_validation_rules", ())
    ]
    nested_rules = [
        rule
        for name, field in getattr(model, "model_fields", {}).items()
        for nested in _nested_models(field.annotation)
        for rule in _collect_judged_rules(nested, f"{prefix}{name}", seen)
    ]
    return [*model_rules, *nested_rules]


def _nested_models(annotation: Any) -> list[type]:
    """The judged models a field's annotation contains, through lists and unions."""
    if get_origin(annotation) is Annotated:
        return [model for arg in get_args(annotation) for model in _nested_models(arg)]
    arguments = get_args(annotation)
    if arguments:
        return [model for arg in arguments for model in _nested_models(arg)]
    if isinstance(annotation, type) and hasattr(annotation, "collect_per_field_rules"):
        return [annotation]
    return []


def _append_section(sections: list[str], section: str) -> None:
    """Add a prompt section when the builder produced one."""
    if section:
        sections.append(section)
