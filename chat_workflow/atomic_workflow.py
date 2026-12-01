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

from .atomic_workflow_config import AtomicWorkflowConfig
from .confirmation import ConfirmationPolicy, confirmation_policy, confirms
from .conversation import Conversation
from .exceptions import (
    AtomicWorkflowFailedError,
    InvalidResponseError,
    MaxRetriesExceededError,
    ValidationError,
)
from .models import (
    AgentIntent,
    Continue,
    Failure,
    FrameworkMessage,
    No,
    Success,
    TurnResult,
)
from .transcript import render
from .turn_budget import TurnBudget

if TYPE_CHECKING:
    from .confirmation import ConfirmationPolicy

TResult = TypeVar("TResult")

__all__ = ["AtomicWorkflow"]

def _rejection_correction(exc: MaxRetriesExceededError) -> str:
    """The turn a rejected result earns: ask for the facts it could not hold.

    Resampling cannot fix a rule that failed for data the conversation does
    not contain — every retry answers from the same history. The rejection
    is therefore fed back as a turn, where the model can ask the user and
    the user can answer, bounded by the step's turn budget like any
    correction.
    """
    reasons = " ".join(exc.reason.split())
    limit = AtomicWorkflow._REJECTION_CORRECTION_LIMIT
    if len(reasons) > limit:
        reasons = reasons[: limit - 1].rstrip() + "…"
    return (
        "Your result was rejected by its own rules:\n"
        f"{reasons}\n\n"
        "The missing values are the user's, not yours: do not send the same "
        "result again and do not invent them. Ask for what is still missing, "
        "then return the completed result."
    )



class AtomicWorkflow(Generic[TResult]):
    """Drives a single atomic workflow: one LLM conversation that produces a typed result.

    Takes an :class:`AtomicWorkflowConfig`, then :meth:`process_turn` steps
    through the conversation loop. The LLM returns an :class:`AgentResponse`
    whose ``intent`` determines what happens next (continue / success / failure).

    The conversation — and so the transcript — belongs to a
    :class:`~chat_workflow.conversation.Conversation`; this class owns the turn
    rules (intent, turn limit) and nothing about the model.
    """

    # A rejection's own words are the rule that was broken, with its evidence
    # and a suggested repair; the turn keeps the rule and drops the bulk.
    _REJECTION_CORRECTION_LIMIT: ClassVar[int] = 2000
    # A file step may need several content corrections; the session budget
    # still bounds the run.
    _MAX_FILE_ATTEMPTS: ClassVar[int] = 10
    # View/edit/validate rounds inside one file turn.
    _MAX_FILE_REQUESTS: ClassVar[int] = 40

    # Whether this step had a user of its own. A chat-off step's turns are
    # internal; the transcript projection must not show them as conversation.
    chat: bool = True

    def __init__(
        self,
        *,
        config: AtomicWorkflowConfig[TResult],
        chat: bool = True,
    ):
        self.turn_count = 0
        self.chat = chat
        self.max_turns = config.max_turns
        # The session-wide guard. A direct AtomicWorkflow without a session
        # budget gets its own from the config.
        self.budget = config.budget or TurnBudget(config.max_turns)
        self.step_name = config.step_name
        self.step_inputs = config.step_inputs or {}
        self.file_output = config.file_output
        self.file_attempts = 0
        self.max_file_attempts = self._MAX_FILE_ATTEMPTS
        # A deterministic check of the result against the step's inputs.
        # It returns the error the model must correct, or None. Set by the
        # decorator from the step's declared validator.
        self.result_validator: (
            Callable[[TResult, dict[str, Any]], str | None] | None
        ) = None
        # A failure is provisional until the step has had one turn to continue.
        self._failure_given_a_turn = False
        self.model = config.model
        self.response_model = config.response_model
        self.on_continue: Callable[[Continue], TurnResult[TResult]] = config.on_continue
        self.on_success: Callable[[Success[TResult]], TurnResult[TResult]] = config.on_success
        self.on_failure: Callable[[Failure], AtomicWorkflowFailedError] = config.on_failure
        self.debug = config.debug
        self.usage = RunUsage()
        self._conversation = config.conversation or Conversation(
            model=config.model,
            provider=config.provider,
            instructions=self._instructions(config),
            output_type=config.response_model,
            api_base=config.api_base,
            api_key_env=config.api_key_env,
            messages=self._initial_transcript(config),
            output_retries=config.output_retries,
            transport_retries=config.transport_retries,
            unusable_resends=config.unusable_resends,
            max_requests=config.max_requests,
            max_tokens=config.max_tokens,
            timeout_seconds=config.request_timeout_seconds,
            extra_headers=config.extra_headers,
            temperature=config.temperature,
            thinking=True,
            final_output_type=config.final_response_model,
            tools=config.tools,
            deps=config.deps,
        )
        # Where this step begins in the one session transcript. A standalone
        # conversation has no session transcript; its turns are its own.
        self.initial_message_count = getattr(
            self._conversation, "transcript_start", 0
        )
        # The confirmation is part of this step's turn loop, not a second
        # step and not a policy owned by the caller. The step decides whether
        # its own result can be shown and accepted.
        self.confirmation: ConfirmationPolicy | None = None
        context = config.confirmation
        if chat and context is not None and confirms(context.result_type):
            self.confirmation = confirmation_policy(
                io=context.io,
                confirmed=context.confirmed,
                messages=getattr(
                    self._conversation, "transcript", self.messages
                ),
                key=context.key,
            )

    @property
    def messages(self) -> list[ModelMessage]:
        """The transcript: the conversation's message list, not a rendering."""
        return self._conversation.messages

    def _has_turn_room(self) -> bool:
        """True while the session budget has another model turn.

        ``max_turns=None`` removes the bound: the step ends when the model
        returns success or failure, so there is no last turn to force.
        """
        return not self.budget.exhausted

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
            last_turn = self.budget.take()
            self.turn_count += 1
            # The last turn is told so: a model that would ask again is given
            # one turn to answer with what it has, and the step still fails if
            # it will not. The session budget is the only turn limit.
            final_turn = last_turn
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
                # the output retries already gave it the rejection.
                if final_turn or not self.chat:
                    raise
                user_input = _rejection_correction(exc)
                continue

            if response.intent == AgentIntent.CONTINUE:
                if not self.chat:
                    raise InvalidResponseError(
                        "A chat-off step returned 'continue'; its output schema "
                        "does not permit a question."
                    )
                return self.on_continue(response)
            if response.intent == AgentIntent.SUCCESS:
                try:
                    if self.result_validator is not None:
                        error = self.result_validator(
                            response.result, self.step_inputs
                        )
                        if error:
                            # The result is wrong against its inputs. The model
                            # gets the error as a framework system turn and
                            # corrects it; the wrong draft is never shown.
                            self._conversation.transcript.append(
                                ModelRequest(
                                    parts=[FrameworkMessage(text=error).part()]
                                )
                            )
                            user_input = None
                            continue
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
                    self._conversation.transcript.append(
                        ModelRequest(
                            parts=[FrameworkMessage(text=str(exc)).part()]
                        )
                    )
                    user_input = None
                    continue
                return self.on_success(response)
            if response.intent == AgentIntent.FAILURE:
                if not self._failure_given_a_turn and self._has_turn_room():
                    # A step sometimes calls failure when the conversation is
                    # hard — a skeptical user, a thin description, a correction
                    # it did not want. Give it one turn to continue before
                    # accepting that the result cannot be produced.
                    self._failure_given_a_turn = True
                    user_input = (
                        "You returned failure. Continue with what you were "
                        "given: propose the result, or ask the one question you "
                        "still need. Failure is only for a user who refuses to "
                        "engage or input that cannot be interpreted."
                    )
                    continue
                error = self.on_failure(response)
                error.messages = list(self.messages)
                error.message = (
                    f"{error.message}\n\n━━━ CONVERSATION TRANSCRIPT ━━━\n"
                    f"{render(self.messages)}"
                )
                if self.debug:
                    self.debug.on_error(error)
                raise error

            raise InvalidResponseError(
                f"Invalid intent received: {response.intent}"
            )

    def _file_result(self, content: str) -> Any:
        """The artifact this attempt produced.

        An empty content means the model edited the file with
        ``str_replace_editor`` and the file stands. It is read from disk, never
        overwritten with the empty answer: writing it would erase the edit a
        previous attempt made.
        """
        assert self.file_output is not None
        if content == "" and self.file_output.path.exists():
            return self.file_output.artifact_type.load(path=self.file_output.path)
        return self.file_output.artifact_type.write(
            content, path=self.file_output.path
        )

    def _file_rejection_message(self, message: str) -> str:
        """Add the editor hint when the rejected file is editable text."""
        if self.file_output is None or self.file_output.mode != "text":
            return message
        return (
            message
            + f"\n\nThe file is at {self.file_output.path}. Use the "
            "`str_replace_editor` tool to view and edit it, then return "
            "success with an empty content."
        )

    def _process_file_turn(self, user_input: str | None) -> TurnResult[TResult]:
        """One file attempt: write it, validate it, retry on a content error."""
        assert self.file_output is not None
        if self.file_attempts >= self.max_file_attempts:
            raise ValidationError(
                "The file content was rejected and the file retry budget is spent."
            )
        self.file_attempts += 1
        self.file_output.reset()
        last_turn = self.budget.take()
        self.turn_count += 1
        turn = self._conversation.send(
            user_input, final_turn=last_turn, chat_off=True
        )
        if self.file_output.transport == "structured":
            response = turn.output
            if isinstance(response, Failure):
                self._conversation.transcript.append(
                    ModelRequest(
                        parts=[
                            FrameworkMessage(
                                text=self._file_rejection_message(response.message)
                            ).part()
                        ]
                    )
                )
                if self.file_attempts >= self.max_file_attempts:
                    raise self.on_failure(response)
                return self._process_file_turn(None)
            if not isinstance(response, Success):
                raise InvalidResponseError(
                    "A file step's structured answer must be success or failure."
                )
            content = response.result.content
        elif self.file_output.transport == "tool":
            content = self.file_output.content()
            if not self.file_output.received:
                self._conversation.transcript.append(
                    ModelRequest(
                        parts=[
                            FrameworkMessage(
                                text=(
                                    "The file is still empty. Call the "
                                    "`write_file` tool with the complete file "
                                    "content; do not put the content in a message."
                                )
                            ).part()
                        ]
                    )
                )
                if self.file_attempts >= self.max_file_attempts:
                    raise ValidationError(
                        "The file content was not written; the file retry "
                        "budget is spent."
                    )
                return self._process_file_turn(None)
        else:
            content = getattr(turn.output, "data", turn.output)
        try:
            artifact = self._file_result(content)
        # lucidlint: ignore broad-except file content validation is the model's correction
        except Exception as exc:
            self._conversation.transcript.append(
                ModelRequest(
                    parts=[
                        FrameworkMessage(
                            text=self._file_rejection_message(str(exc))
                        ).part()
                    ]
                )
            )
            if self.file_attempts >= self.max_file_attempts:
                raise
            return self._process_file_turn(None)
        return self.on_success(
            Success(intent=AgentIntent.SUCCESS, result=artifact)
        )

    def _call_llm(self, user_input: str | None = None, *, final_turn: bool = False) -> Any:
        """One turn with the model, timed for the debug stream."""
        started = time.monotonic()
        if self.debug:
            self.debug.on_request(self.messages, self.model)
        turn = self._conversation.send(
            user_input, final_turn=final_turn, chat_off=not self.chat
        )
        self.usage.incr(turn.usage)
        if self.debug:
            duration_ms = (time.monotonic() - started) * 1000
            self.debug.on_response(turn.output, duration_ms)
        return turn.output

    @staticmethod
    def _instructions(config: AtomicWorkflowConfig[TResult]) -> str:
        """The step's instructions, plus any system message given as initial context."""
        instructions = [config.system_prompt]
        for message in config.initial_messages or []:
            if message.get("role") == "system":
                instructions.append(message.get("content") or "")
        return "\n\n".join(part for part in instructions if part.strip())

    @staticmethod
    def _initial_transcript(config: AtomicWorkflowConfig[TResult]) -> list[ModelMessage]:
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
