"""The one path from this library to a model.

Every model call — a workflow step's turn, the rule judge, an eval's user
simulation — is a :class:`Conversation`. It owns three things no caller should
re-implement:

* **the transcript.** PydanticAI's message list, kept here and returned on
  every turn, is the record of what the model said and was told: thinking,
  tool calls, tool returns and retry prompts included. A workflow step writes
  to the session's one transcript and reads a visible projection of it; a
  standalone conversation (an eval's user simulation) owns its own list. The
  rule judge writes its own list too, recorded on the session's log as a
  detached conversation so a failure keeps its request and reasoning without
  its turns joining the user's conversation. There is no second transcript.
* **the retry policy, one class per failure.** Transport failures are the
  provider SDK's business and are invisible. A response with no usable content
  is resent without a prompt: the model never learns it happened. A rejected
  output is a visible retry prompt carrying the validator's own complaint.
  A tool's own failure is a tool *result*, not a retry.
* **the budgets.** Each of those channels has its own count; a caller that
  judges model output as content (the review evals) sets them to zero.

A conversation is configured once and sent to repeatedly; its transcript
accumulates across turns.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any, ClassVar, Generic, cast

from pydantic import BaseModel, ValidationError
from pydantic_ai import Agent, AgentRunResult, ToolFailed
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart, UserPromptPart
from pydantic_ai.models import Model
from pydantic_ai.output import ToolOutput
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits

from ..exceptions import InvalidResponseError, MaxRetriesExceededError
from ..models import Continue, FrameworkMessage, Success
from ..providercatalog import ProviderCatalog, ProviderType
from ..session_log import DetachedConversation, SessionLog
from ..turn_budget import TurnBudget
from .modelturn import ModelTurn, T
from .providerlog import ProviderLog
from .rejectionguidance import RejectionGuidance
from .resend import Resend
from .resendunusable import ResendUnusable
from .sessionbudget import SessionBudget
from .transcript import Transcript

__all__ = ["Conversation"]


class Conversation(Generic[T]):
    """A model, its prompt, and the transcript of one conversation.

    ``output_retries`` is the answer channel: the answer is a call to the
    ``answer`` tool (the endpoint enforces a tool's schema even when it ignores
    ``response_format``), so a rejected answer — a wrong field or a business
    rule — is fed back with the rejection and the model is asked to correct it.
    That is also the budget for a malformed call to a step's own tools.
    ``transport_retries`` is the provider SDK's resend for 429/5xx/connection
    failures — invisible, because it says nothing about the conversation.
    ``unusable_resends`` is the no-content resend above.
    """

    # The effort every reasoning request asks for. Medium is enough for this
    # work; thinking is what matters, not the level.
    REASONING_EFFORT = "medium"

    # A step may return a long generated module or a full structured result. The
    # provider default is often small enough to truncate the JSON mid-string,
    # which looks like a syntax error rather than a token limit.
    _DEFAULT_MAX_TOKENS: ClassVar[int] = 16384
    # Provider SDK: one attempt; whole request (all attempts); first streamed event.
    DEFAULT_ATTEMPT_TIMEOUT_SECONDS: ClassVar[float] = 60.0
    DEFAULT_REQUEST_TIMEOUT_SECONDS: ClassVar[float] = 120.0
    DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS: ClassVar[float] = 15.0
    DEFAULT_OUTPUT_RETRIES: ClassVar[int] = 2
    DEFAULT_TRANSPORT_RETRIES: ClassVar[int] = 2

    # The prompt a provider needs when the step opens the conversation: a
    # request that ends on the instructions alone is answered with an empty
    # completion.
    OPENING_PROMPT: ClassVar[str] = "Start the conversation."

    # lucidlint: ignore long-param-list the parameters are independent knobs; one production site names each
    def __init__(
        self,
        *,
        model: str,
        provider: ProviderType = "openrouter",
        prompt: str,
        output_type: Any,
        api_base: str | None = None,
        api_key_env: str | None = None,
        messages: Sequence[ModelMessage] = (),
        transcript: list[ModelMessage] | None = None,
        start: int = 0,
        output_retries: int = DEFAULT_OUTPUT_RETRIES,
        transport_retries: int = DEFAULT_TRANSPORT_RETRIES,
        unusable_resends: int = 1,
        max_tokens: int | None = None,
        attempt_timeout_seconds: float = DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        first_event_timeout_seconds: float = DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS,
        temperature: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        final_output_type: Any = None,
        tools: Sequence[Callable[..., Any]] = (),
        deps: Any = None,
        thinking: bool = False,
        model_client: Model | None = None,
        file_mode: bool = False,
        output_validator: Callable[..., Any] | None = None,
        question_validator: Any = None,
        budget: TurnBudget | None = None,
        detached_label: str | None = None,
        log: SessionLog | None = None,
    ) -> None:
        self.model: str = model
        # A conversation made beside the session — the rule judge, the eval's
        # conversation judge — records itself here: its own message list, its
        # outcome and its failure. A step's conversation has no label because
        # its turns are the session's transcript.
        self._detached: DetachedConversation | None = None
        self._detached_started: float | None = None
        if detached_label is not None:
            session_log = log or SessionLog.current()
            if session_log is not None:
                self._detached = session_log.detached_conversation(detached_label)
                self._detached_started = time.monotonic()
        # The one transcript, and the visible projection this conversation
        # starts from. For a workflow step the transcript is the session's;
        # for a standalone conversation it is its own list.
        if transcript is None and self._detached is not None:
            transcript = self._detached.messages
        self._history: Transcript = Transcript(messages, transcript=transcript, start=start)
        self._provider: ProviderType = provider
        self._api_base: str | None = api_base
        self._api_key_env: str | None = api_key_env
        self._prompt: str = prompt  # lucidlint: ignore duplicate-block distinct fields
        self._output_type: Any = output_type
        self._output_retries: int = output_retries
        self._transport_retries: int = transport_retries
        self._unusable_resends: int = unusable_resends
        self._max_tokens: int = max_tokens if max_tokens is not None else self._DEFAULT_MAX_TOKENS
        # lucidlint: ignore duplicate-block the three timeouts are distinct request settings
        self._attempt_timeout_seconds: float = attempt_timeout_seconds
        self._request_timeout_seconds: float = request_timeout_seconds
        self._first_event_timeout_seconds: float = first_event_timeout_seconds
        self._temperature: float | None = temperature
        self._extra_headers: dict[str, str] | None = dict(extra_headers) if extra_headers else None
        self._final_output_type: Any = final_output_type
        self._tools: tuple = tuple(self._failed_as_result(tool) for tool in tools)
        self._deps: Any = deps
        self._provider_log: ProviderLog = ProviderLog()
        # The usage of the last completed turn; ask() exposes it so a caller
        # that judges outside a session can still account for the call.
        self._last_usage: RunUsage = RunUsage()
        # The usage of the turn in flight, kept when that turn fails so a
        # detached record still accounts for the requests that were made.
        self._turn_usage: RunUsage = RunUsage()
        # The messages of a run that failed; send() records them, so the log
        # keeps the model's reasoning and tool traffic when a run gives up.
        self._failed_messages: list[ModelMessage] = []
        self._thinking: bool = thinking
        self._file_mode: bool = file_mode
        self._output_validator: Callable[..., Any] | None = output_validator
        self._question_validator: Any = question_validator  # lucidlint: ignore duplicate-block distinct fields
        self._budget: TurnBudget | None = budget
        # The injection seam for tests: a FunctionModel scripts a whole turn
        # without a network or a provider SDK. Production builds the real one
        # on the first send — constructing a step must not need a key — and
        # keeps it for the conversation's later turns.
        self._model: Model | None = model_client

    @property
    def messages(self) -> list[ModelMessage]:
        """The request history: the visible context plus this step's turns."""
        return self._history.messages

    @property
    def prompt(self) -> str:
        """The step's system prompt, exactly as sent."""
        return self._prompt

    @property
    def last_usage(self) -> RunUsage:
        """The usage of the last completed turn."""
        return self._last_usage

    @messages.setter
    def messages(self, value: Sequence[ModelMessage]) -> None:
        self._history.messages = value

    @property
    def transcript(self) -> list[ModelMessage]:
        """The one transcript this conversation writes to."""
        return self._history.target

    @property
    def transcript_start(self) -> int:
        """Where this step began in the transcript."""
        return self._history.start

    def bind_budget(self, budget: TurnBudget) -> None:
        """Charge this conversation's model requests to a session budget."""
        self._budget = budget

    def send(
        self,
        prompt: str | None = None,
        *,
        final_turn: bool = False,
        chat_off: bool = False,
    ) -> ModelTurn[T]:
        """One turn: *prompt* (or the opening prompt), then the typed result.

        ``prompt`` may be ``None`` when the transcript already ends with a user
        turn — a step that was given its opening context as initial messages.
        ``final_turn`` tells the model this is its last chance: a step that
        would otherwise keep asking is told to answer with what it has.
        """
        if not prompt or not prompt.strip():
            has_user_turn = any(
                isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts)
                for message in self.messages
            )
            prompt = None if has_user_turn else self.OPENING_PROMPT

        resender = ResendUnusable(self._unusable_resends)
        try:
            if self._model is None:
                self._model = ProviderCatalog.build_model(
                    provider=self._provider,
                    model=self.model,
                    api_base=self._api_base,
                    api_key_env=self._api_key_env,
                )
            self._provider_log = ProviderLog.attach(self._model)
            one_turn = final_turn or chat_off
            result_type = (self._final_output_type or self._output_type) if one_turn else self._output_type
            # A workflow step's answer is an output tool. The two turn shapes are
            # two tools, so Pydantic validates each shape and a success has no
            # message field to fill. A plain-text model call (an eval's user
            # simulation) is not a structured answer and must not be forced through
            # a tool schema. A file step returns the file itself: text or a binary
            # file part, never a tool envelope.
            if result_type is str:
                output_spec: Any = str
            elif self._file_mode and not (isinstance(result_type, type) and issubclass(result_type, BaseModel)):
                output_spec = result_type
            elif one_turn:
                output_spec = [
                    ToolOutput(Success[result_type], name="success", strict=True),
                ]
            else:
                output_spec = [
                    ToolOutput(Continue, name="continue", strict=True),
                    ToolOutput(Success[result_type], name="success", strict=True),
                ]
            agent = cast(
                Agent[Any, T],
                Agent(
                    self._model,
                    tools=self._tools,
                    output_type=output_spec,
                    system_prompt=self._prompt
                    + (
                        "\n\n## Final turn\n"
                        "No further turn will be offered. Use the success tool with the "
                        "complete result."
                        if final_turn and not self._file_mode
                        else ""
                    ),
                    # lucidlint: ignore record-shape this is PydanticAI's retry-budget mapping, a library wire shape
                    retries={"output": self._output_retries, "tools": self._output_retries},
                    capabilities=[
                        resender,
                        RejectionGuidance(),
                        *([SessionBudget(self._budget)] if self._budget is not None else []),
                    ],
                ),
            )
            if self._question_validator is not None:
                agent.output_validator(self._question_validator.validate)
            if self._output_validator is not None:
                agent.output_validator(self._output_validator)
            result = self._run_with_transport_retries(agent, prompt, final_turn=final_turn)
        except UnexpectedModelBehavior as exc:
            self._record_failed_run()
            self._record_detached(error=f"MaxRetriesExceededError: {self._rejection(exc)}")
            raise MaxRetriesExceededError(
                self._output_retries,
                reason=f"{self._rejection(exc)}{self._provider_log.suffix()}",
            ) from exc
        # BaseException, not Exception: an interrupted or cancelled judge is the
        # failure a record is most needed for, and CancelledError is not an
        # Exception. The run's partial turns are already kept; record them, then
        # let the interrupt propagate.
        except BaseException as exc:
            self._record_failed_run()
            self._record_detached(error=f"{type(exc).__name__}: {exc}")
            raise

        output: Any = result.output
        turn = ModelTurn(
            output=output,
            messages=result.new_messages(),
            usage=result.usage,
            resends=tuple(resender.resends),
        )
        self._history.append(turn.messages)
        self._last_usage = turn.usage
        self._record_detached(output=output)
        return turn

    def ask(self, prompt: str | None = None) -> T:
        """One structured call: the success result, or an error on failure."""
        turn = self.send(prompt, final_turn=True)
        output = turn.output
        if isinstance(output, Success):
            return output.result
        raise InvalidResponseError("A one-turn call continued instead of returning a result.")

    def _record_failed_run(self) -> None:
        """Keep a failed run's turns in the transcript, then forget them."""
        if self._failed_messages:
            self._history.append(self._failed_messages)
            self._failed_messages = []

    def _record_detached(self, *, output: Any = None, error: str | None = None) -> None:
        """Keep this conversation's messages and outcome in its detached record.

        Called at the end of every turn, so a judge's thinking and tool traffic
        are on the record even when the run failed. A conversation with no
        detached record does nothing.
        """
        if self._detached is None:
            return
        self._detached.messages[:] = list(self.messages)
        self._detached.usage = self._turn_usage
        self._detached.error = error
        if self._detached_started is not None:
            self._detached.duration_s = time.monotonic() - self._detached_started
        if isinstance(output, Success):
            self._detached.result = output.result
        elif error is not None:
            self._detached.error = error

    def _run_with_transport_retries(
        self, agent: Agent[Any, T], prompt: str | None, *, final_turn: bool = False
    ) -> AgentRunResult[T]:
        """One turn, resent when the gateway reports its upstream failing.

        PydanticAI retries the statuses that mean "try again" (429, 5xx). The
        gateway uses a 400 with its own code for the same situation, which
        PydanticAI rightly treats as the caller's fault; this class is the one
        place that knows the exception. A body that is not the promised JSON is
        a transport failure too: the request never reached the model, so it is
        resent.
        """
        attempts = self._transport_retries + 1
        self._failed_messages = []
        for attempt in range(attempts):
            try:
                return self._run_turn_sync(agent, prompt, final_turn=final_turn)
            except ModelAPIError as exc:
                if not Resend.is_transport_failure(exc) or attempt + 1 >= attempts:
                    raise
        raise AssertionError("unreachable: the last attempt raises")

    def _run_turn_sync(
        self, agent: Agent[Any, T], prompt: str | None, *, final_turn: bool = False
    ) -> AgentRunResult[T]:
        """Run one async turn from synchronous code, even inside a running loop."""

        def run() -> AgentRunResult[T]:
            return asyncio.run(self._run_turn(agent, prompt, final_turn=final_turn))

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return run()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(run).result()

    async def _run_turn(
        self, agent: Agent[Any, T], prompt: str | None, *, final_turn: bool = False
    ) -> AgentRunResult[T]:
        """One run inside its own task, with the model client opened and closed.

        ``run_sync`` starts a loop per call but never closes the client it
        opened on it; the async context manager does, so a conversation does
        not leave sockets to the garbage collector.
        """
        self._turn_usage = RunUsage()
        async with agent:
            history = list(self.messages)
            has_instructions = any(
                isinstance(message, ModelRequest)
                and any(
                    isinstance(part, SystemPromptPart)
                    and FrameworkMessage.parse(part.content if isinstance(part.content, str) else "") is None
                    for part in message.parts
                )
                for message in history
            )
            if prompt is None and not has_instructions:
                # When the model is given a history and no new prompt,
                # PydanticAI does not add the agent's system prompt. The
                # instructions are part of the request, not an optional extra.
                # A framework system turn is not the instructions, so it does
                # not suppress them.
                history.insert(0, ModelRequest(parts=[SystemPromptPart(self._prompt)]))
            # The run is iterated, not awaited, so a failed run still leaves
            # its turns in the record. A model that exhausts the session
            # budget, or a provider that gives up, explains itself in the
            # messages it produced; dropping them hides the reasoning.
            async with agent.iter(
                prompt,
                message_history=history,
                model_settings=self.model_settings(),
                deps=self._deps,
                # The session turn budget is the only limit. PydanticAI's
                # default request_limit of 50 is not a product limit.
                usage_limits=UsageLimits(request_limit=None),
            ) as run:
                try:
                    async for _ in run:
                        pass
                except BaseException:
                    self._failed_messages = run.new_messages()
                    self._turn_usage = run.usage
                    raise
                self._turn_usage = run.usage
                if run.result is None:
                    raise UnexpectedModelBehavior("The run ended without a result.")
                return run.result

    def model_settings(self) -> ModelSettings:
        """The settings every request carries (budgets, limits, headers)."""
        # A plain dict because the reasoning effort is a provider-specific key:
        # PydanticAI's portable ``ModelSettings`` type does not name it, but the
        # OpenAI model reads it, and a dynamic gateway route needs it.
        settings: dict[str, Any] = dict(
            ModelSettings(
                max_tokens=self._max_tokens,
                timeout=self._attempt_timeout_seconds,
                request_timeout=self._request_timeout_seconds,
                first_event_timeout=self._first_event_timeout_seconds,
                max_retries=self._transport_retries,
                thinking=self._thinking,
            )
        )
        if self._temperature is not None:
            settings["temperature"] = self._temperature
        # ``thinking=True`` is the portable switch, but PydanticAI only maps it
        # to an effort for a model id its profile knows. A gateway route such as
        # ``openai/dynamic/fallback2`` is unknown, so the request would carry no
        # effort and the provider would reason not at all. Medium is enough for
        # this work; the response's reasoning is then parsed from its
        # ``reasoning``/``reasoning_content`` field.
        if self._thinking and self._provider == "openai":
            settings["openai_reasoning_effort"] = self.REASONING_EFFORT
        if self._extra_headers:
            settings["extra_headers"] = self._extra_headers
        return cast(ModelSettings, settings)

    @staticmethod
    def _failed_as_result(tool: Callable[..., Any]) -> Callable[..., Any]:
        """A tool that raises returns a failure the model can read.

        The model adapts in the same run; a raised exception would end the turn
        and tell it nothing. A tool that fails is a result, not a retry — the
        retry budget is for a call the model got wrong.
        """

        @wraps(tool)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Evidence for the blind catch: the contract of a step's tool is "return
            # an answer or fail"; PydanticAI turns ToolFailed into a result the model
            # reads, while any other exception ends the turn with nothing to read.
            # A caller's tool may raise anything (an SDK error, a KeyError from its
            # own data), so no narrower set can be named.
            try:
                return tool(*args, **kwargs)
            except ToolFailed:
                # a tool that raised ToolFailed itself already says what failed
                raise
            except Exception as exc:  # noqa: BLE001 — any failure is the tool's answer
                raise ToolFailed(f"{type(exc).__name__}: {exc}") from exc

        return wrapper

    @staticmethod
    def _rejection(exc: BaseException) -> str:
        """The rejection that consumed the last retry, not only the retry count.

        ``UnexpectedModelBehavior`` is raised ``from`` the validation error that
        spent the final retry, so its cause names the fields or rules the answer
        broke. The rejected value is kept whole: Pydantic's ``str`` truncates it,
        which hides the exact text the model has to correct.
        """
        cause = exc.__cause__
        if isinstance(cause, ValidationError):
            details: list[str] = []
            for error in cause.errors(include_url=False, include_context=False):
                location = ".".join(str(part) for part in error["loc"])
                details.append(f"{location}: {error['msg']}")
                if "input" in error:
                    rejected = error["input"]
                    text = rejected if isinstance(rejected, str) else json.dumps(rejected, indent=2, default=str)
                    details.append(f"Rejected value:\n{text}")
            if details:
                return "\n\n".join(details)
        text = str(cause).strip() if cause is not None else ""
        return text or str(exc)
