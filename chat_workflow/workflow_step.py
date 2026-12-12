from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
)
from pydantic_ai.usage import RunUsage

from .confirmation import ConfirmationContext, ConfirmationPolicy, confirmation_policy, confirms
from .conversation import Conversation
from .exceptions import (
    InvalidResponseError,
    MaxRetriesExceededError,
    WorkflowStepFailedError,
)
from .file_artifact import FileOutput, FileResult
from .models import (
    AgentIntent,
    Continue,
    Failure,
    FrameworkMessage,
    No,
    Success,
    TurnResult,
)
from .streamingdebug import StreamingDebug
from .turn_budget import TurnBudget
from .workflow_step_config import WorkflowStepConfig

if TYPE_CHECKING:
    from .confirmation import ConfirmationPolicy

TResult = TypeVar("TResult")

__all__ = ["WorkflowStep"]


def _rejection_correction(exc: MaxRetriesExceededError) -> str:
    """The turn a rejected result earns: ask for the facts it could not hold.

    Resampling cannot fix a rule that failed for data the conversation does
    not contain — every retry answers from the same history. The rejection
    is therefore fed back as a turn, where the model can ask the user and
    the user can answer, bounded by the step's turn budget like any
    correction.
    """
    reasons = " ".join(exc.reason.split())
    limit = WorkflowStep._REJECTION_CORRECTION_LIMIT
    if len(reasons) > limit:
        reasons = reasons[: limit - 1].rstrip() + "…"
    return (
        "Your result was rejected by its own rules:\n"
        f"{reasons}\n\n"
        "Ask for what is still missing if it is the user's, or correct the "
        "result from what the conversation already holds; do not invent a "
        "value and do not send the same result again."
    )


# lucidlint: ignore latent-class the paths share the turn loop, budget and transcript; one step runtime
class WorkflowStep(Generic[TResult]):
    """Drives a single workflow step: one LLM conversation that produces a typed result.

    Takes a :class:`WorkflowStepConfig`, then :meth:`process_turn` steps
    through the conversation loop. The LLM returns an :class:`AgentResponse`
    whose ``intent`` determines what happens next (continue / success / failure).

    The conversation — and so the transcript — belongs to a
    :class:`~chat_workflow.conversation.Conversation`; this class owns the turn
    rules (intent, turn limit) and nothing about the model.
    """

    # A rejection's own words are the rule that was broken, with its evidence
    # and a suggested repair; the turn keeps the rule and drops the bulk.
    _REJECTION_CORRECTION_LIMIT: ClassVar[int] = 2000
    # Whether this step had a user of its own. A chat-off step's turns are
    # internal; the transcript projection must not show them as conversation.
    chat: bool = True

    def __init__(
        self,
        *,
        config: WorkflowStepConfig[TResult],
        chat: bool = True,
    ):
        self.chat = chat
        self.max_turns: int | None = config.max_turns
        # A chat-on step may repair a rejected result in conversation only when
        # it opts in; otherwise the rejection ends the run.
        self.chat_on_retry: bool = config.chat_on_retry
        # The session-wide guard. A direct WorkflowStep without a session
        # budget gets its own from the config.
        self.budget: TurnBudget = config.budget or TurnBudget(config.max_turns)
        self.step_name: str = config.step_name
        self.step_inputs: dict[str, Any] = config.step_inputs or {}
        self.file_output: FileOutput | None = config.file_output
        self.file_result: FileResult | None = config.file_result
        # A deterministic check of the result against the step's inputs.
        # It returns the error the model must correct, or None. Set by the
        # decorator from the step's declared validator.
        self.result_validator: Callable[[TResult, dict[str, Any]], str | None] | None = None
        self.model: str = config.model
        self.response_model: Any = config.response_model
        self.on_continue: Callable[[Continue], TurnResult[TResult]] = config.on_continue
        self.on_success: Callable[[Success[TResult]], TurnResult[TResult]] = config.on_success
        self.on_failure: Callable[[Failure], WorkflowStepFailedError] = config.on_failure
        self.debug: StreamingDebug | None = config.debug
        self.usage: RunUsage = RunUsage()
        self._conversation: Conversation = config.conversation or Conversation(
            model=config.model,
            provider=config.provider,
            prompt=self._prompt(config),
            output_type=config.response_model,
            api_base=config.api_base,
            api_key_env=config.api_key_env,
            messages=self._initial_transcript(config),
            output_retries=config.output_retries,
            transport_retries=config.transport_retries,
            unusable_resends=config.unusable_resends,
            budget=self.budget,
            max_tokens=config.max_tokens,
            attempt_timeout_seconds=config.attempt_timeout_seconds,
            request_timeout_seconds=config.request_timeout_seconds,
            first_event_timeout_seconds=config.first_event_timeout_seconds,
            extra_headers=config.extra_headers,
            temperature=config.temperature,
            thinking=True,
            final_output_type=config.final_response_model,
            tools=config.tools,
            deps=config.deps,
        )
        self._conversation.bind_budget(self.budget)
        # Where this step begins in the one session transcript. A standalone
        # conversation has no session transcript; its turns are its own.
        self.initial_message_count: int = getattr(self._conversation, "transcript_start", 0)
        # The confirmation is part of this step's turn loop, not a second
        # step and not a policy owned by the caller. The step decides whether
        # its own result can be shown and accepted.
        self.confirmation: ConfirmationPolicy | None = None
        context = config.confirmation
        if context is not None and self._confirmation_applies(chat, context):
            self.confirmation = confirmation_policy(
                io=context.io,
                confirmed=context.confirmed,
                messages=getattr(self._conversation, "transcript", self.messages),
                key=context.key,
            )

    @staticmethod
    def _confirmation_applies(chat: bool, context: ConfirmationContext) -> bool:
        """A chat step with a confirmable result asks for confirmation."""
        return chat and confirms(context.result_type)

    def _asks_again_after_rejection(self, final_turn: bool) -> bool:
        """A rejected turn may continue only in chat, when the step opted in, and not on the final turn."""
        return not final_turn and self.chat and self.chat_on_retry

    @property
    def turn_count(self) -> int:
        """Model requests spent by this step; the session budget's count."""
        return self.budget.turn_count

    @property
    def messages(self) -> list[ModelMessage]:
        """The transcript: the conversation's message list, not a rendering."""
        return self._conversation.messages

    @property
    def prompt(self) -> str:
        """The system prompt this step sent, exactly as the model saw it."""
        return self._conversation.prompt

    def _reject_result(self, error: str) -> None:
        """Feed a rejected result back as a framework turn, not a user turn."""
        self._conversation.transcript.append(ModelRequest(parts=[FrameworkMessage(text=error).part()]))

    def _result_error(self, result: Any) -> str | None:
        """The step's own check of a result, or the error it must correct."""
        if self.result_validator is None:
            return None
        try:
            return self.result_validator(result, self.step_inputs)
        # lucidlint: ignore broad-except every result-check failure is the model's correction
        except Exception as exc:
            return str(exc)

    def _failure_error(self, response: Failure) -> WorkflowStepFailedError:
        """The failure; the transcript lives in the run record, not the error text."""
        error = self.on_failure(response)
        error.messages = list(self.messages)
        if self.debug:
            self.debug.on_error(error)
        return error

    def process_turn(self, user_input: str | None = None) -> TurnResult[TResult]:
        """Take the next turn, with the corrections that turn needs.

        A correction — a rejected result, an answer that promises content it
        does not give, an early finish — is a turn of its own and consumes the
        session's shared budget. The budget is what ends a model that will not
        stop asking; no branch can add a turn past it or pass it to a callee.
        A session with ``max_turns=None`` has no such budget: it ends only on
        success or failure, and never receives a forced final turn.
        """
        if self.file_output is not None:
            return self._process_file_turn(user_input)
        while True:
            # The conversation charges every request to the session budget;
            # the last request is told so.
            final_turn = self.budget.at_last_turn
            try:
                response = self._call_llm(user_input, final_turn=final_turn)
            except MaxRetriesExceededError as exc:
                # A rejection is about the result, not the sample: every retry
                # answered with what the user had already given. Resampling
                # cannot produce data the conversation does not hold, so the
                # rejection becomes a turn — the model asks for what the result
                # is missing and the user gets to answer it. Without this, a
                # draft that omits a required fact ends the run and loses the
                # conversation.
                # A chat-off step has no user to ask for the missing values;
                # the output retries already gave it the rejection. A step
                # that did not opt into chat-on-retry ends here too.
                if not self._asks_again_after_rejection(final_turn):
                    raise
                user_input = _rejection_correction(exc)
                continue

            if response.intent == AgentIntent.CONTINUE:
                return self.on_continue(response)
            if response.intent == AgentIntent.SUCCESS:
                error = self._result_error(response.result)
                if error:
                    # The result is wrong against its inputs. The model gets
                    # the error as a framework system turn and corrects it;
                    # the wrong draft is never shown.
                    self._reject_result(error)
                    user_input = None
                    continue
                try:
                    if self.confirmation is not None:
                        verdict = self.confirmation.ask(response.result)
                        if isinstance(verdict, No):
                            # The proposal, the user's answer and the framework
                            # instruction are already in this conversation; the
                            # next turn corrects the same result.
                            user_input = None
                            continue
                # lucidlint: ignore broad-except every post-result check failure is the model's correction
                except Exception as exc:
                    # Any check or render failure is the model's to correct.
                    # The message is the framework turn; the user saw nothing.
                    self._reject_result(str(exc))
                    user_input = None
                    continue
                return self.on_success(response)
            if response.intent == AgentIntent.FAILURE:
                raise self._failure_error(response)

            raise InvalidResponseError(f"Invalid intent received: {response.intent}")

    def _process_file_turn(self, user_input: str | None) -> TurnResult[TResult]:
        """A file turn uses the same result checks as an object turn.

        The artifact's own deterministic and judged rules run inside the
        output validator; the step's `result_validator` runs here, exactly as
        it does for an object result.
        """
        assert self.file_result is not None
        while True:
            response = self._call_llm(user_input, final_turn=self.budget.at_last_turn)
            if isinstance(response, Failure):
                raise self._failure_error(response)
            artifact = self.file_result.artifact
            if artifact is None:
                raise InvalidResponseError("The file answer was not validated.")
            error = self._result_error(artifact)
            if error:
                self._reject_result(error)
                user_input = None
                continue
            return self.on_success(Success(intent=AgentIntent.SUCCESS, result=artifact))

    def _call_llm(self, user_input: str | None = None, *, final_turn: bool = False) -> Any:
        """One turn with the model, timed for the debug stream."""
        started = time.monotonic()
        if self.debug:
            self.debug.on_request(self.messages, self.model)
        turn = self._conversation.send(user_input, final_turn=final_turn, chat_off=not self.chat)
        self.usage.incr(turn.usage)
        if self.debug:
            duration_ms = (time.monotonic() - started) * 1000
            self.debug.on_response(turn.output, duration_ms)
        return turn.output

    @staticmethod
    def _prompt(config: WorkflowStepConfig[TResult]) -> str:
        """The step's prompt, plus any initial context message."""
        instructions = [config.prompt]
        for message in config.initial_messages or []:
            if message.get("role") == "system":
                instructions.append(message.get("content") or "")
        return "\n\n".join(part for part in instructions if part.strip())

    @staticmethod
    def _initial_transcript(config: WorkflowStepConfig[TResult]) -> list[ModelMessage]:
        """Initial context as transcript messages.

        The config keeps its ``role``/``content`` shape: it is the caller's
        way of seeding a step, not a second message model. A system message is
        instructions, not a turn, and is folded into the prompt above.
        """
        messages: list[ModelMessage] = []
        for message in config.initial_messages or []:
            role = message.get("role")
            content = message.get("content") or ""
            if role == "user":
                messages.append(ModelRequest.user_text_prompt(content))
            elif role == "assistant":
                messages.append(ModelResponse(parts=[TextPart(content)]))
        return messages
