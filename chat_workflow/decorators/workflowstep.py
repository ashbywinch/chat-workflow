"""The @atomic_workflow_step decorator: one function becomes one conversation."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from ..conversation_rules import DEFAULT_RULES as _DEFAULT_CONVERSATION_RULES
from ..models import ConversationCriterion
from ..workflow_step_config import WorkflowStepConfig
from .stepcall import StepCall
from .stepdefinition import StepDefinition
from .steppolicy import StepPolicy

__all__ = ["atomic_workflow_step"]


# lucidlint: ignore closures,long-param-list the decorator names each option once
def atomic_workflow_step(
    func: Callable[..., Any] | None = None,
    *,
    conversation_validation_rules: list[ConversationCriterion] | None = None,
    chat: bool = True,
    chat_on_retry: bool = False,
    result_validator: Callable[[Any, dict[str, Any]], str | None] | None = None,
    step_config: type[WorkflowStepConfig] = WorkflowStepConfig,
) -> Callable[..., Any]:
    """Auto-orchestrates an LLM workflow step using its docstring as system prompt.

    ``session``, ``debug``, ``tools`` and ``deps`` are the
    decorator's own parameters: they are removed before the prompt's params
    section is built, so a step cannot also name one of them.

    Return type must be a Pydantic model. Docstring supports {param} interpolation.

    ``chat=False`` means the workflow has no user conversation: its request
    shape is success/failure only, so it cannot ask; it produces the result
    from its inputs. A chat-on step's result is shown and confirmed in its own
    conversation.

    ``result_validator`` checks the model's result against the step's inputs
    and returns the error the model must correct, or None. The error is fed
    back as a framework turn; the wrong draft is never shown.

    ``chat_on_retry`` (default off) lets a chat-on step repair a rejected
    result in the conversation: it either fixes the result and resubmits, or
    asks the user for the one missing fact. A step without it ends on the
    rejection.

    ``step_config`` carries the default prompt texts; a derived config
    replaces any of them without touching the composer.
    """
    if chat_on_retry and not chat:
        raise TypeError("chat_on_retry requires a chat-on step: a chat-off step has no user to ask.")
    author_rules = conversation_validation_rules or []
    merged_rules: dict[str, str] = {rule.label: rule.description for rule in _DEFAULT_CONVERSATION_RULES}
    for rule in author_rules:
        merged_rules[rule.label] = rule.description
    # The judge's criteria; the step renders the same text so the agent knows the standard.

    def _decorator(f: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(f)
        def wrapper(*args, **kwargs):
            session = kwargs.pop("session", None)
            debug = kwargs.pop("debug", None)
            # A step's tools are not prompt parameters: they never render into
            # the params section.
            tools = kwargs.pop("tools", ())
            deps = kwargs.pop("deps", None)
            output_path = kwargs.pop("output_path", None)

            if session is None:
                raise TypeError(f"Workflow step '{f.__name__}' requires 'session' parameter")

            return StepDefinition(
                StepCall(
                    function=f,
                    args=args,
                    kwargs=kwargs,
                    session=session,
                    debug=debug,
                    tools=tools,
                    deps=deps,
                    output_path=output_path,
                ),
                StepPolicy(
                    chat=chat,
                    conversation_rules=merged_rules,
                    chat_on_retry=chat_on_retry,
                    result_validator=result_validator,
                    step_config=step_config,
                ),
            ).run()

        attached = True
        for marker in ("_is_workflow", "_is_workflow_step"):
            setattr(wrapper, marker, attached)
        wrapper._chat = chat  # type: ignore[attr-defined]  # the step decorator attaches this metadata
        wrapper.__conversation_rules__ = merged_rules  # type: ignore[attr-defined]  # the step decorator attaches this metadata
        return wrapper

    if func is not None:
        return _decorator(func)
    return _decorator
