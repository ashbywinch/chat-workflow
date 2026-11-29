"""Decorators for chat-workflow: @atomic_workflow and @composite_workflow."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel, TypeAdapter

from .atomic_workflow import AtomicWorkflow
from .atomic_workflow_config import AtomicWorkflowConfig
from .confirmation import confirmation_policy, confirms
from .conversation import Conversation
from .conversation_rules import DEFAULT_RULES as _DEFAULT_CONVERSATION_RULES
from .exceptions import AtomicWorkflowFailedError
from .models import AgentAnswer, FinalAnswer, Success, TurnResult
from .prompt_builder import build_params_section, format_docstring
from .streamingdebug import StreamingDebug
from .transcript import conversation_messages
from .turn_budget import DEFAULT_SESSION_MAX_TURNS, TurnBudget
from .types_meta import resolve_return_type


def _inner_model(return_type: Any) -> Any:
    """Return the result model behind a return type, unwrapping list[Model]."""
    origin = get_origin(return_type)
    if origin is Annotated:
        return _inner_model(get_args(return_type)[0])
    if origin is list:
        args = get_args(return_type)
        if args:
            return args[0]
    return return_type


def _is_result_model(return_type: Any) -> bool:
    """True for a Pydantic model, a list of one, or plain text."""
    if return_type is str:
        return True
    inner = _inner_model(return_type)
    return isinstance(inner, type) and issubclass(inner, BaseModel)


def _build_checklist_section(rules: dict[str, str]) -> str:
    lines = ["## Conversation checklist", "Apply these to your own behaviour:"]
    for label, description in rules.items():
        lines.append(f"- **{label}**: {description}")
    return "\n".join(lines)


def _build_validation_rules_section(return_type: Any) -> str:
    """Put the result model's class-level validation rules in the prompt."""
    model = _inner_model(return_type)
    rules = getattr(model, "_validation_rules", None)
    if not rules:
        return ""
    heading = getattr(model, "_validation_rules_heading", "Quality rules for the result")
    lines = [
        f"## {heading}",
        "These describe the finished thing. They are not a request to "
        "review, grade, or report on it.",
    ]
    lines.extend(f"- {rule}" for rule in rules)
    return "\n".join(lines)


def _output_defs(return_type: Any) -> frozenset[str]:
    """Model names already defined in the output schema, so input Shapes can be skipped."""
    if return_type is None:
        return frozenset()
    try:
        schema = TypeAdapter(AgentAnswer[return_type]).json_schema()
    # lucidlint: ignore broad-except a return type that cannot build a schema has no output defs
    except Exception:
        try:
            schema = TypeAdapter(FinalAnswer[return_type]).json_schema()
        # lucidlint: ignore broad-except a return type that cannot build a schema has no output defs
        except Exception:
            return frozenset()
    return frozenset(schema.get("$defs", {}))


# lucidlint: ignore long-param-list the prompt sections are independent inputs; one call site names each
def _build_system_prompt(
    raw_func: Callable[..., Any],
    kwargs: dict[str, Any],  # lucidlint: ignore record-shape the step's kwargs are arbitrary per function
    *,
    return_type: Any,
    conversation_rules: dict[str, str],
    chat: bool,
    instructions: str | None = None,
) -> str:
    """Build the system prompt from the session, the step and its rules.

    ``instructions`` is the session's overall how — the session component's
    docstring — and comes first. The step contributes its docstring (the
    procedure), its parameters, the conversation checklist, the result model's
    class-level rules, and the user's words for the internal names.
    """
    sections: list[str] = []

    if instructions and instructions.strip():
        sections.append(instructions.strip())

    docstring = format_docstring(raw_func.__doc__, **kwargs).strip()
    if docstring:
        sections.append(docstring)

    params_section = build_params_section(
        raw_func,
        kwargs,
        skip_shapes=_output_defs(return_type),
    )
    if params_section:
        sections.append(params_section.strip())

    if chat:
        sections.append(_opening_section())

    if chat and conversation_rules:
        sections.append(_build_checklist_section(conversation_rules))

    validation_section = _build_validation_rules_section(return_type)
    if validation_section:
        sections.append(validation_section)

    sections.extend(_turn_policy_sections(chat, return_type))

    return "\n\n".join(sections)


def _opening_section() -> str:
    """The start-of-step instruction; the step's docstring chooses the move."""
    return (
        "## Start of the step\n"
        "Say in one sentence what this step is doing and why. Then make "
        "your first substantive move: say what you can already see from the "
        "inputs, or ask the one question the step needs. Do not ask the user "
        "to name a thing the inputs already name, and do not ask them to "
        "supply or confirm something the inputs already contain. Do not return "
        "the complete result in the first response unless the inputs already "
        "contain all of it and the user has confirmed it."
    )


def _turn_policy_sections(chat: bool, return_type: Any) -> list[str]:
    """The turn policy, finishing and one-shot rules."""
    sections: list[str] = []
    # The model now sees its own previous structured turns in the transcript,
    # so the turn policy has to be stated rather than inferred: without it a
    # cooperative "that's all, please finalize" gets another question and the
    # step runs to its turn limit.
    sections.append(
        "## When to finish\n"
        "Use intent='continue' only while you still need something from the "
        "user. When the user says they are done, agrees with what you "
        "proposed, or has supplied what the result needs, return "
        "intent='success' — every value in the result must come from what "
        "they told you. A question they left unanswered does not hold the "
        "result back: finish with what they did give. A confirmation is not a "
        "failure: when the user agrees with a draft you already have, return "
        "success with it unchanged — never failure because they supplied "
        "nothing new. Return failure only when you cannot produce the result "
        "at all: the user refuses to engage, the input cannot be interpreted, "
        "or the turn limit is reached without the values the result requires. "
        "Do not invent a value they did not give to avoid that failure."
    )
    sections.append(
        "## Finishing\n"
        "A success carries the result and no message: return the complete "
        "object and stop. Do not write prose to accompany it. When the user "
        "corrects or adds something, update the result; when it is unchanged, "
        "return it as it is. Do not present, announce, or ask for a second "
        "approval of the result: the result itself is the answer. If the user "
        "asks what a word or type means, answer that in a continue before you "
        "finish. Do not comment on the quality of what they said."
    )
    if not chat and getattr(_inner_model(return_type), "__name__", "") != "TextReply":
        sections.append(
            "## One-shot derivation\n"
            "This step has no user to ask. Return your best draft from the "
            "inputs. Uncertainty is not a failure: a draft is a proposal the "
            "user confirms or corrects in the next step. When the inputs name "
            "the work but not its steps, propose the steps people usually take "
            "for that work; when they name the work but not its inputs, "
            "propose the documents or information people usually already have. Return failure only when "
            "the inputs contain nothing relevant to the result at all."
        )

    return sections


# lucidlint: ignore closures,long-param-list the closures capture one step's config; a class adds no state
def _setup_atomic_workflow(
    system_prompt: str,
    actual_return_type: Any,
    debug: Any,
    session: Any,
    *,
    chat: bool,
    tools: Any = (),
    deps: Any = None,
    single_turn: bool = False,
    step_name: str = "step",
    step_inputs: dict[str, Any] | None = None,  # lucidlint: ignore record-shape the step's inputs are its parameters
) -> AtomicWorkflow:
    """Create and configure an AtomicWorkflow on the session's transcript.

    A chat-on step is one turn in the session's conversation, so it starts from
    that transcript. A chat-off step (a greeting, a closing, a one-shot
    generation) has no user conversation of its own: its inputs are its
    parameters, and replaying the session would invite it to answer the
    conversation again.
    """
    budget = getattr(session, "budget", None) or TurnBudget(DEFAULT_SESSION_MAX_TURNS)
    conversation = Conversation(
        model=session.config.model,
        provider=session.config.provider,
        instructions=system_prompt,
        output_type=AgentAnswer[actual_return_type],
        final_output_type=FinalAnswer[actual_return_type],
        messages=conversation_messages(session.state.messages) if chat else [],
        api_base=session.config.api_base,
        api_key_env=session.config.api_key_env,
        output_retries=getattr(session.config, "max_retries", 2),
        transport_retries=getattr(session.config, "max_retries", 2),
        timeout_seconds=session.config.request_timeout_seconds,
        extra_headers=getattr(session.config, "extra_headers", None),
        temperature=getattr(session.config, "temperature", None),
        # Every step reasons; the conversation supplies the gateway's effort.
        thinking=True,
        # A scripted model for tests; production leaves this None and builds
        # the real one from the provider fields above.
        model_client=getattr(session.config, "model_client", None),
        tools=tools,
        deps=deps,
    )

    def _on_success(response: Success[Any]) -> TurnResult[Any]:
        return TurnResult[Any].success(response.result)

    return AtomicWorkflow(
        config=AtomicWorkflowConfig(
            system_prompt=system_prompt,
            response_model=AgentAnswer[actual_return_type],
            final_response_model=FinalAnswer[actual_return_type],
            max_turns=budget.max_turns,
            budget=budget,
            single_turn=single_turn,
            step_name=step_name,
            step_inputs=step_inputs,
            initial_messages=None,
            on_continue=lambda response: TurnResult[actual_return_type].continuing(
                response.message
            ),
            on_success=_on_success,
            on_failure=lambda response: AtomicWorkflowFailedError(response.message),
            debug=debug,
            model=session.config.model,
            provider=session.config.provider,
            api_base=session.config.api_base,
            api_key_env=session.config.api_key_env,
            transport_retries=getattr(session.config, "max_retries", 2),
            request_timeout_seconds=session.config.request_timeout_seconds,
            extra_headers=getattr(session.config, "extra_headers", None),
            temperature=getattr(session.config, "temperature", None),
            conversation=conversation,
        ),
        chat=chat,
    )


def _attach_result_behaviour(
    workflow: AtomicWorkflow,
    *,
    session: Any,
    result_type: Any,
    result_transform: Callable[[Any, dict[str, Any]], Any] | None,
    key: str,
) -> None:
    """Give a step the result handling its shape earns: transform, confirm."""
    if result_transform is not None:
        workflow.result_transform = result_transform
    if workflow.chat and confirms(result_type):
        workflow.confirmation = confirmation_policy(
            session=session,
            messages=workflow.messages,
            key=key,
        )


# lucidlint: ignore closures,long-param-list the closures capture one step's config; a class adds no state
def atomic_workflow(
    func: Callable[..., Any] | None = None,
    *,
    # lucidlint: ignore record-shape the pairs come from the shared rule catalogue
    conversation_validation_rules: list[tuple[str, str]] | None = None,
    chat: bool = True,
    single_turn: bool = False,
    result_transform: Callable[[Any, dict[str, Any]], Any] | None = None,
) -> Callable[..., Any]:
    """Auto-orchestrates an LLM atomic workflow using its docstring as system prompt.

    ``session``, ``debug``, ``tools`` and ``deps`` are the
    decorator's own parameters: they are removed before the prompt's params
    section is built, so a step cannot also name one of them.

    Return type must be a Pydantic model. Docstring supports {param} interpolation.
    Accepts a ``session`` parameter (:class:`~chat_workflow.session.Session`).

    ``chat=False`` means the workflow has no user conversation: a ``continue``
    is fed back as an in-context correction and retried within the turn budget.
    A chat-on step's result is shown and confirmed in its own conversation.

    ``single_turn=True`` is a one-turn text step: a ``continue`` is not
    offered, so it completes without asking the user. The opening turn is the
    one-turn turn; a correction after a rejection may continue.

    ``result_transform`` normalises the model's result before it is shown or
    returned. Use it for a value the inputs already fixed — an agreed name —
    not for a second model turn.
    """
    author_rules = conversation_validation_rules or []
    merged_rules: dict[str, str] = dict(_DEFAULT_CONVERSATION_RULES)
    for label, description in author_rules:
        merged_rules[label] = description

    def _decorator(f: Callable[..., Any]) -> Callable[..., Any]:
        raw_func = f.__func__ if isinstance(f, classmethod) else f

        @wraps(f)
        def wrapper(*args, **kwargs):
            session = kwargs.pop("session", None)
            debug = kwargs.pop("debug", None)
            # A step's tools are not prompt parameters: they never render into
            # the params section.
            tools = kwargs.pop("tools", ())
            deps = kwargs.pop("deps", None)

            if session is None:
                raise TypeError(
                    f"Atomic workflow '{f.__name__}' requires 'session' parameter"
                )

            state = session.state
            actual_return_type = resolve_return_type(raw_func, f, args, kwargs)

            if actual_return_type is None or not _is_result_model(actual_return_type):
                raise TypeError(
                    f"@atomic_workflow function '{f.__name__}' return type resolves "
                    f"to '{actual_return_type}' which is not a Pydantic model or "
                    "a list of one"
                )

            system_prompt = _build_system_prompt(
                raw_func,
                kwargs,
                return_type=actual_return_type,
                conversation_rules=merged_rules,
                chat=chat,
                instructions=session.instructions,
            )
            if getattr(session, "budget", None) is None:
                # A step called directly, outside SessionComponent, owns the
                # session's runaway guard. Steps do not declare a limit.
                session.budget = TurnBudget(DEFAULT_SESSION_MAX_TURNS)

            if debug is None and session.config.debug:
                debug = StreamingDebug()

            workflow = _setup_atomic_workflow(
                system_prompt,
                actual_return_type,
                debug,
                session,
                chat=chat,
                tools=tools,
                deps=deps,
                step_name=f.__name__,
                step_inputs=dict(kwargs),
            )
            _attach_result_behaviour(
                workflow,
                session=session,
                result_type=actual_return_type,
                result_transform=result_transform,
                key=raw_func.__qualname__,
            )
            result = session.run(workflow=workflow, chat=chat)
            state.initial_result = result

            if result.result is None:
                raise AtomicWorkflowFailedError(
                    "Atomic workflow completed but no result was produced"
                )

            return result.result

        attached = True
        for marker in ("_is_workflow", "_is_workflow_step"):
            setattr(wrapper, marker, attached)
        wrapper._chat = chat  # type: ignore[attr-defined]  # the step decorator attaches this metadata
        wrapper._single_turn = single_turn  # type: ignore[attr-defined]  # the step decorator attaches this metadata
        wrapper.__conversation_rules__ = merged_rules  # type: ignore[attr-defined]  # the step decorator attaches this metadata
        return wrapper

    if func is not None:
        return _decorator(func)
    return _decorator


def composite_workflow(func: Callable[..., Any]) -> Callable[..., Any]:
    """Passes through to the wrapped function. Caller must provide ``session=``."""

    raw_func = func.__func__ if isinstance(func, classmethod) else func

    @wraps(raw_func)
    def wrapper(*args, **kwargs):
        session = kwargs.get("session")
        if session is not None:
            if getattr(session, "budget", None) is None:
                session.budget = TurnBudget(DEFAULT_SESSION_MAX_TURNS)
            return raw_func(*args, **kwargs)

        raise TypeError(
            f"Composite workflow '{raw_func.__name__}' requires 'session' parameter"
        )

    attached = True
    for marker in ("_is_workflow", "_is_workflow_step"):
        setattr(wrapper, marker, attached)

    if isinstance(func, classmethod):
        return classmethod(wrapper)
    return wrapper
