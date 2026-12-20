from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from .confirmation import ConfirmationContext
from .conversation import Conversation
from .file_artifact import FileOutput, FileResult
from .models import Continue, Success, TurnResult
from .providercatalog import ProviderType
from .streamingdebug import StreamingDebug
from .turn_budget import TurnBudget

TResult = TypeVar("TResult")

__all__ = ["WorkflowStepConfig"]


@dataclass
# lucidlint: ignore duplicate-module the module holds exactly its namesake class; a module and its class are not copies
class WorkflowStepConfig(Generic[TResult]):
    """Configuration for a :class:`WorkflowStep`.

    The budget fields are separate channels because the failures are different
    things. ``transport_retries`` resends a request the provider failed
    (429/5xx/connection); the model never sees it. ``output_retries`` feeds a
    rejected response back with its rejection, so the model can correct it.
    ``unusable_resends`` replaces a response that carried nothing (a blank or
    thinking-only completion) without telling the model. A caller that treats
    the output as content under test — an eval of the model's judgement — sets
    ``output_retries`` to 0: a malformed answer is a failure, not a draft.
    """

    # The default prompt for a chat-on step. A derived config replaces it whole.
    DEFAULT_PROMPT: ClassVar[str] = (
        "On your first turn, say in one sentence, in user friendly language, "
        "what this step is doing and "
        "why, based on the inputs and outputs. Then:\n\n"
        "On every turn, if the inputs or what the user has said so far, together "
        "with your domain knowledge, broadly suggest the output: synthesise and "
        "propose *one* thing at a time, taking the user's feedback and following "
        "their lead to discuss.\n\n"
        "If the output isn't easy to derive from the inputs and what the user "
        "has said, even with domain knowledge, start with one open question "
        "and use active listening to allow the user to explore the problem.\n\n"
        "Use more specific questions if the exploration doesn't cover the full "
        "output. When the user gives a detailed answer, use every fact in it; "
        "do not ask for a fact they already gave.\n\n"
        "Ask at most one thing per turn.\n\n"
        "- A statement is a complete turn; it asks nothing: \"The agenda is one "
        "material.\"\n"
        "- A confirmation is one ask: \"Does that sound right?\"\n"
        "- A confirmation plus a question is two asks: \"Does that sound right? "
        "Where does that come from?\"\n"
        "- Two things joined by 'and' are two asks: \"What kind of work do you "
        "do, and what do you produce?\"\n"
        "- A list of questions is several asks: \"What do you call it? Who uses "
        "it? Where do you keep it?\"\n"
        "- A question offering a choice is one ask: \"Which is more urgent: "
        "speed or accuracy?\"\n\n"
        "If you have a second question, ask it in the next turn, after the user "
        "replies.\n\n"
        "The inputs are context: use them without asking the user to confirm "
        "them. If the user corrects one of them, accept the correction and use "
        "the user's value in the result; do not insist on the input.\n\n"
        "If the user asks for something outside this step, acknowledge it in "
        "one sentence and return to what this step produces; do not take up "
        "the other task. A request for your opinion or a suggestion about "
        "the output — its content, its shape, or how it is used — is part "
        "of this step: give one concrete suggestion in that message.\n\n"
        "The fields' user labels give you appropriate user friendly "
        "terminology to use. Describe the result itself in plain words, using "
        "the user's words when they have them. If the user introduces other "
        "terminology, use that instead.\n\n"
        "Write like a warm, friendly, conversational professional, not like an "
        "interrogation or talking to a robot.\n\n"
        "Continue only while you still need something from the user.\n\n"
        "If the user's answer would break a rule, explain clearly how it would "
        "break the rule and discuss with the user what alternative option "
        "would be appropriate.\n\n"
        "Never ask the user to confirm a fact they have already given or "
        "confirmed. Once every value is established or follows from what they "
        "said, return success.\n\n"
        "Only when the user has provided or explicitly approved enough "
        "information to generate an object that will pass ALL checks, return "
        "success.\n\n"
        "If the user's last message asks a question or makes a request, answer "
        "it — or acknowledge it in one sentence when it is outside this step — "
        "in a continue turn first. Return success on the turn after that, even "
        "if the result was already ready."
    )
    # The prompt for a chat-off step: there is no user to talk to.
    NO_USER_PROMPT: ClassVar[str] = (
        "No user is available. Produce the result from the instructions and the inputs."
    )

    prompt: str
    # A model or a union alias: what the request's schema is built from, so it
    # is not `type[...]` — that is the point of the field.
    response_model: Any
    # The local conversation bound when a WorkflowStep is constructed
    # directly, as unit tests do. In the normal path the session owns one
    # budget shared by every step. ``None`` is no bound: the step ends on
    # success, never because a count ran out, so there is no final turn to
    # force.
    max_turns: int | None
    # Each turn's outcome reaches the handler that asked for it, so a handler
    # reads the fields that shape actually has: a continue has a message and
    # no result, a success the reverse.
    on_continue: Callable[[Continue], TurnResult[TResult]]
    on_success: Callable[[Success[TResult]], TurnResult[TResult]]
    # The call frame: the step's name, and the user-facing parameters it was
    # called with. The transcript records these so a multi-step run can be read
    # as calls going in and out, not as one undifferentiated conversation.
    step_name: str = "step"
    step_inputs: dict[str, Any] | None = None
    # The session-wide budget. A direct WorkflowStep without one gets a
    # local budget from ``max_turns``.
    budget: TurnBudget | None = None
    # The step's own confirmation context. The step constructs and owns the
    # confirmation part; the caller only supplies the channel, the accepted
    # draft store, the key and the result type.
    confirmation: ConfirmationContext | None = None
    # A file step's target: the artifact type and the path it writes.
    file_output: FileOutput | None = None
    # The validator that produced the file; its artifact is the step's result.
    file_result: FileResult | None = None
    initial_messages: list[dict[str, str]] | None = None
    debug: StreamingDebug | None = None
    model: str = "default-model"
    provider: ProviderType = "openrouter"
    api_base: str | None = None
    api_key_env: str | None = None
    # The injection seam: tests pass a Conversation built on a scripted model.
    # Production leaves this None and the step builds one from the fields above.
    conversation: Conversation | None = None
    output_retries: int = 2
    transport_retries: int = 2
    unusable_resends: int = 1
    max_tokens: int = 16384
    attempt_timeout_seconds: float = Conversation.DEFAULT_ATTEMPT_TIMEOUT_SECONDS
    request_timeout_seconds: float = Conversation.DEFAULT_REQUEST_TIMEOUT_SECONDS
    first_event_timeout_seconds: float = Conversation.DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS
    extra_headers: dict[str, str] | None = None
    temperature: float | None = None
    # Whether a rejected result may be repaired in conversation instead of
    # ending the run. Off by default: a rejection is final unless the step
    # opts in, and a chat-on-retry step is told the two endings it has.
    chat_on_retry: bool = False
    # The answer shapes used on the last allowed turn (no `continue`).
    final_response_model: Any = None
    # The step's own tools: plain functions whose signature is the schema the
    # model is given. `deps` is what a tool receives from the caller.
    tools: Sequence[Callable[..., Any]] = ()
    deps: Any = None
