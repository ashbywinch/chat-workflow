"""Shared helpers for eval tests that call real LLMs."""

import inspect
import json
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, override

from pydantic import BaseModel, Field
from pydantic_ai.messages import ModelRequest

from chat_workflow import (
    Config,
    Confirmation,
    Conversation,
    Session,
    SessionLog,
)
from chat_workflow.confirmation import ConfirmationContext
from chat_workflow.session import UserIO
from chat_workflow.transcript import (
    StoredDetachedConversation,
    TranscriptView,
    dump,
    entries,
    render_call_trace,
    render_session_tree,
)
from chat_workflow.turn_budget import DEFAULT_SESSION_MAX_TURNS, TurnBudget
from tests.evalstats import record_eval_judge_tokens, record_eval_tokens

_DEFAULT_TRANSCRIPT_DIR = Path(__file__).parent.parent.parent / "test-results" / "transcripts"


class _Timeouts(TypedDict):
    """The three request deadlines a Conversation carries."""

    attempt_timeout_seconds: float
    request_timeout_seconds: float
    first_event_timeout_seconds: float


def _timeouts(config: Any) -> _Timeouts:
    """The configured deadlines, with defaults for a test's fake config."""
    return _Timeouts(
        attempt_timeout_seconds=getattr(
            config, "attempt_timeout_seconds", Conversation.DEFAULT_ATTEMPT_TIMEOUT_SECONDS
        ),
        request_timeout_seconds=getattr(
            config, "request_timeout_seconds", Conversation.DEFAULT_REQUEST_TIMEOUT_SECONDS
        ),
        first_event_timeout_seconds=getattr(
            config, "first_event_timeout_seconds", Conversation.DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS
        ),
    )

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.json"

# The gateway caches a completion by request body and replays it without
# calling the model. An eval that is served a stored answer measures the cache,
# not the prompt. A cold reasoning route also needs more than the production
# timeout, so the eval ceiling is explicit.
_EVAL_OVERRIDES = {
    "llm": {
        "extra_headers": {"cf-aig-skip-cache": "true"},
        "attempt_timeout_seconds": 150,
        "request_timeout_seconds": 300,
        "first_event_timeout_seconds": 15,
    }
}


def make_config() -> Config:
    """The house config, with the gateway cache bypassed and room for a cold call."""
    config = Config(_CONFIG_PATH, overrides=_EVAL_OVERRIDES)
    if config.provider == "openai" and not config.api_base:
        raise RuntimeError(
            "OPENAI_BASE_URL is not set. Evals route through Cloudflare AI Gateway: "
            "set OPENAI_BASE_URL and OPENAI_API_KEY in .env or the shell environment. "
            "`make setup` only creates the blank .env from .env.example."
        )
    key_env = config.api_key_env or "OPENAI_API_KEY"
    if not os.getenv(key_env):
        raise RuntimeError(
            f"{key_env} is not set. Evals call the real model through Cloudflare AI "
            "Gateway; put the gateway token in .env or the shell environment."
        )
    return config


def make_tools(io, config: Config | None = None) -> Session:
    return Session(
        io=io,
        state=SessionLog(),
        config=config or make_config(),
    )


def eval_timeout(config: Config) -> int:
    """A ceiling for one eval, derived from the budget the workflow may spend."""
    return int(config.request_timeout_seconds * (config.max_retries + 1)) + 15


_DEFAULT_TRANSCRIPT_DIR = Path(__file__).parent.parent.parent / "test-results" / "transcripts"

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.json"


def _echoes_persona(text: str, persona: str) -> bool:
    """True when the user bot repeated its own role prompt instead of replying."""
    reply = " ".join(text.split()[:6]).casefold()
    role = " ".join(persona.split()[:6]).casefold()
    return bool(reply) and reply == role


def _looks_garbled(text: str) -> bool:
    """True for a completion that is not a sentence a person would write."""
    words = text.split()
    if not words:
        return True
    stars = text.count("*")
    if stars > 20 or any(line.count("*") > 8 for line in text.splitlines()):
        return True
    if any(character in "（）［］｛｝" for character in text):
        return True
    # The gateway also decodes into another script entirely: CJK, kana,
    # Hangul, or Cyrillic in an English persona's reply is a decode fault.
    if any(
        "\u0400" <= character <= "\u04ff"
        or "\u3040" <= character <= "\u30ff"
        or "\u4e00" <= character <= "\u9fff"
        or "\uac00" <= character <= "\ud7af"
        for character in text
    ):
        return True
    # "ceslsOTEL" / "WTEA" style tokens: internal capitals are a decode fault,
    # not a word a person typed.
    if any(
        len(word) > 4 and any(c.islower() for c in word[:2]) and any(c.isupper() for c in word[2:]) for word in words
    ):
        return True
    weird = sum(1 for word in words if not any(character.isalnum() for character in word) or len(word) > 40)
    return len(words) >= 5 and weird / len(words) > 0.4


class AgentIO(UserIO):
    """UserIO implementation backed by an LLM — plays a realistic user role.

    The user bot is a :class:`~chat_workflow.conversation.Conversation` with a
    persona. Workflow messages are fed to it as user turns; its replies are
    assistant turns. It is a model call like every other one, through the same
    gateway and the same transcript.
    """

    def __init__(self, persona_prompt: str, config: Config):
        self.persona_prompt = (
            "You are role-playing the user in a conversation. Stay in character "
            "as the person described in the private background below. You are "
            "the person asking for help, never the helper. Never offer to "
            "document or plan anything for the other person, never ask what "
            "they produce, and never explain what you are here for. Never say "
            "you are an AI, a model, or an assistant, and never break "
            "character. If a question seems addressed to the wrong person, "
            "answer it as yourself anyway. Reply in English. If the other "
            "person writes in another language, say 'Please continue in "
            "English' and answer in English.\n\n"
            "Your private background is below. The other person cannot see it "
            "and does not know it.\n\n"
            "## Your private background\n\n" + persona_prompt
        )
        self.config = config
        self.outputs: list[str] = []
        self._persona = persona_prompt
        self._conversation = Conversation(
            model=config.model,
            provider=config.provider,
            prompt=self.persona_prompt,
            output_type=str,
            api_base=config.api_base,
            api_key_env=config.api_key_env,
            output_retries=config.max_retries,
            transport_retries=config.max_retries,
            **_timeouts(config),
            extra_headers=config.extra_headers,
            temperature=0.7,
        )

    @property
    def shared_messages(self):
        """The conversation the workflow agent and the user bot share.

        The persona is in the instructions, not here; this is only what the
        two bots have actually said to each other.
        """
        return self._conversation.messages

    @override
    def display(self, message: str) -> None:
        """Capture what the workflow agent said."""
        self.outputs.append(message)
        clean = message.removeprefix("\nAssistant: ").strip()
        if clean:
            self._conversation.messages.append(ModelRequest.user_text_prompt(clean))
            # A long pipeline outgrows the user bot's context. The bot needs
            # the recent exchange; its persona is in the instructions.
            if len(self._conversation.messages) > 16:
                self._conversation.messages = self._conversation.messages[-16:]

    @override
    def confirm(self) -> Confirmation:
        """Choose yes, or no with a reason, as a structured answer.

        The proposal and its question are already in the conversation from
        ``echo``; this only asks for the typed answer.
        """
        conversation = Conversation(
            model=self.config.model,
            provider=self.config.provider,
            prompt=self.persona_prompt + "\n\n" + ConfirmationContext.INSTRUCTIONS,
            output_type=Confirmation,
            messages=list(self._conversation.messages),
            api_base=self.config.api_base,
            api_key_env=self.config.api_key_env,
            output_retries=self.config.max_retries,
            transport_retries=self.config.max_retries,
            **_timeouts(self.config),
            extra_headers=self.config.extra_headers,
            temperature=0.7,
        )
        return conversation.ask()

    @override
    def prompt(self, label: str) -> str:
        """Generate the user's reply, resampling a corrupted completion.

        The gateway occasionally returns a completion that decodes to a wall of
        asterisks and broken words. It is a valid string, so the output retry
        does not see it; the eval would then feed it to the workflow as the
        user's turn. Resample from the same history instead.
        """
        helper_said = label.removeprefix("\nYou").strip()
        if helper_said and helper_said != "You":
            self._conversation.messages.append(ModelRequest.user_text_prompt(helper_said))
        before = list(self._conversation.messages)
        for _ in range(3):
            turn = self._conversation.send(None)
            text = turn.output.strip()
            if text and not _looks_garbled(text) and not _echoes_persona(text, self._persona):
                return text
            self._conversation.messages = list(before)
        # Three corrupted completions in a row is a bad route, not a reason to
        # fail the workflow. A neutral turn lets the conversation continue
        # without inventing a confusion signal the judge would react to.
        return "Please continue."


class JudgeVerdict(BaseModel):
    """A single validation rule's verdict on the conversation."""

    rule: str = Field(..., description="Short label of the validation rule")
    passed: bool = Field(..., description="Whether the conversation satisfies this rule")
    explanation: str | None = Field(None, description="Brief explanation if the rule was violated")
    evidence: str | None = Field(
        None,
        description="Exact quote from the transcript that supports a failure",
    )


class JudgeResult(BaseModel):
    """Structured evaluation of conversation quality."""

    verdicts: list[JudgeVerdict] = Field(
        ...,
        description=(
            "Individual verdicts — one per rule. The number of verdicts MUST match the number of rules provided."
        ),
    )



JUDGE_SYSTEM_PROMPT = (
    "You are a strict but fair evaluator of a workflow execution. "
    "The execution trace shows each step as a frame with Input, Conversation "
    "and Output. Input is what the step was called with; Conversation is the "
    "user and assistant turns the step added; Output is the typed result the "
    "step returned. Turns outside a step frame are the caller's own turns. "
    "A rule that names a step and a part is judged on that step's part; a rule "
    "about conversation behaviour is judged on the Conversation frames; a rule "
    "about the artifact is judged on the step's Input and Output. If a rule "
    "names no part, use the part that matches its subject; do not use a part "
    "the rule does not name. Decide PASS or FAIL for each rule and explain "
    "if it failed. The number of verdicts MUST equal the number of rules. "
    "Quote the exact text that supports a FAIL in 'evidence'. Do not propose "
    "a correction: the author diagnoses from your verdict and the transcript. "
    "Your verdict must agree with your "
    "explanation: if the explanation does not name a violation, set "
    "passed=true. Do not fail a rule for something the explanation itself "
    "excuses or judges acceptable."
)
JUDGE_MODEL_ENV = "CHAT_WORKFLOW_JUDGE_MODEL"


def llm_judge(
    rules: dict[str, str],
    transcript: str,
    config: Config,
) -> JudgeResult:
    """Ask an LLM to evaluate a conversation transcript against a list of rules.

    Uses a :class:`~chat_workflow.conversation.Conversation` returning a
    structured JudgeResult with a verdict for each rule. This is more reliable
    than parsing free-text YES/NO from the response.

    The judge is deliberately deterministic: temperature 0.0 and a model that
    can be pinned independently of the agent via ``CHAT_WORKFLOW_JUDGE_MODEL``.
    """
    rules_text = "\n".join(f"{i + 1}. {name}: {desc}" for i, (name, desc) in enumerate(rules.items()))
    conversation = Conversation(
        model=os.getenv(JUDGE_MODEL_ENV) or config.model,
        provider=config.provider,
        prompt=JUDGE_SYSTEM_PROMPT,
        output_type=JudgeResult,
        api_base=config.api_base,
        api_key_env=config.api_key_env,
        output_retries=config.max_retries,
        transport_retries=config.max_retries,
        **_timeouts(config),
        temperature=0.0,
        extra_headers=config.extra_headers,
    )
    result = conversation.ask(f"Rules to evaluate:\n{rules_text}\n\nExecution trace:\n{transcript}")
    record_eval_judge_tokens(conversation.last_usage.total_tokens)
    return result


def _jsonable(value: Any) -> Any:
    """Convert a result object into a JSON-compatible value."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return repr(value)


def format_transcript(
    session: Session,
    *,
    view: TranscriptView = TranscriptView.AUDIT,
) -> str:
    """Render the session tree in the delivered or audit view.

    ``TranscriptView.DELIVERED`` keeps only the turns a person saw.
    ``TranscriptView.AUDIT`` keeps every attempt, including thinking, tool
    traffic and retry prompts.
    """
    return render_session_tree(session, view=view)


def _has_conversation(session: Session) -> bool:
    """True when the session contains at least one user or assistant turn."""
    return any(kind in ("user", "assistant") for item in session.walk() for kind, _ in entries(item.state.messages))


def record_detached_judge_tokens(session: Session) -> None:
    """Add the rule judges' usage in this session tree to the eval report."""
    record_eval_judge_tokens(
        sum(detached.usage.total_tokens for item in session.walk() for detached in item.state.detached)
    )


def save_success_transcript(
    session: Session,
    label: str,
) -> Path | None:
    """Write the full audit transcript of a passing run, when asked.

    ``CHAT_WORKFLOW_SAVE_TRANSCRIPT`` is the explicit switch: the normal suite
    does not write files on success. The transcript is the audit view —
    thinking, tool traffic and framework corrections included — so a reader can
    spot nonsense the judge's rules did not name.
    """
    if not os.environ.get("CHAT_WORKFLOW_SAVE_TRANSCRIPT"):
        return None
    outdir = _DEFAULT_TRANSCRIPT_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"success-{label}-{int(time.time())}.txt"
    path.write_text(render_session_tree(session))
    return path


# The judge's structured verdict is authoritative. A failure is a failure even
# if its prose sounds like a pass; the judge was told to make the two agree.
@dataclass
class RunRecord:
    """One eval run, stored as JSON and rendered as text."""

    test: str
    status: str
    events: list[dict[str, Any]]
    sessions: list[dict[str, Any] | StoredDetachedConversation] | None = None
    result: Any = None
    judge: dict[str, Any] | None = None
    error: str | None = None
    model: str | None = None
    provider: str | None = None
    tokens: int = 0
    duration_s: float | None = None
    prompts: list[dict[str, Any]] | None = None
    files: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "test": self.test,
            "status": self.status,
            "events": self.events,
            "result": self.result,
            "judge": self.judge,
            "error": self.error,
            "model": self.model,
            "provider": self.provider,
            "tokens": self.tokens,
            "duration_s": self.duration_s,
            "sessions": self.sessions,
            "prompts": self.prompts,
            "files": self.files,
        }


def _session_prompts(session: Session) -> list[dict[str, Any]]:
    """The prompt each step sent, tagged with its attempt number."""
    prompts: list[dict[str, Any]] = []
    for item in session.walk():
        attempts: dict[str | None, int] = {}
        for call in item.state.calls:
            if not call.prompt:
                continue
            attempts[call.step] = attempts.get(call.step, 0) + 1
            prompts.append(
                {
                    "step": call.step,
                    "attempt": attempts[call.step],
                    "prompt": call.prompt,
                }
            )
    return prompts


def _session_files(session: Session) -> list[Path]:
    """Every file a step wrote, in session order, including rejected files."""
    files: list[Path] = []
    for item in session.walk():
        for call in item.state.calls:
            candidates = [
                *call.files,
                getattr(call.output, "path", None),
            ]
            for path in candidates:
                if isinstance(path, Path) and path not in files:
                    files.append(path)
    return files


def _session_events(session: Session) -> list[dict[str, Any]]:
    """Flatten the transcript, tagging each entry with its step and attempt."""
    events: list[dict[str, Any]] = []
    for item in session.walk():
        segments = item.state.segments
        calls = item.state.calls
        attempts: dict[str | None, int] = {}
        for index, message in enumerate(item.state.messages):
            segment = next(
                (entry for entry in segments if entry.start <= index < entry.end),
                None,
            )
            step = calls[segment.call].step if segment is not None and segment.call is not None else None
            attempt = None
            if step:
                attempts[step] = attempts.get(step, 0) + 1
                attempt = attempts[step]
            for kind, text in entries([message]):
                event: dict[str, Any] = {
                    "type": kind,
                    "content": text,
                    "session": item.id,
                }
                if step:
                    event["step"] = step
                if attempt is not None:
                    event["attempt"] = attempt
                if item.title:
                    event["title"] = item.title
                events.append(event)
    return events


def session_transcripts(session: Session) -> list[dict[str, Any] | StoredDetachedConversation]:
    """The one transcript, per session, in the stored message form.

    A detached conversation — the rule judge — is stored after its session as
    its own entry, with the label and failure that make a judge timeout
    diagnosable. It is never merged into the session's messages.
    """
    sessions: list[dict[str, Any] | StoredDetachedConversation] = []
    for item in session.walk():
        sessions.append(
            {
                "title": item.title or item.id,
                "messages": json.loads(dump(item.state.messages)),
                "segments": [
                    {"start": segment.start, "end": segment.end, "chat": segment.chat, "call": segment.call}
                    for segment in item.state.segments
                ],
                "result": _jsonable(item.state.final_result),
            }
        )
        for detached in item.state.detached:
            detached_entry: StoredDetachedConversation = {
                "title": detached.label,
                "messages": json.loads(dump(detached.messages)),
                "segments": [],
                "result": _jsonable(detached.result),
                "detached": True,
                "error": detached.error,
                "duration_s": detached.duration_s,
            }
            sessions.append(detached_entry)
    return sessions


@contextmanager
def capture_on_failure(
    session: Session,
    label: str = "conversation",
    result: Any = None,
    judge_result: JudgeResult | None = None,
    started_at: float | None = None,
):
    """Write the run record and a human transcript when the block fails.

    ``<label>-<ts>.json`` is the canonical record (events, result, judge
    verdicts, metadata); ``<label>-<ts>.txt`` is the rendered transcript.
    The full exception traceback remains in ``-exception.txt`` for debugging.
    """
    try:
        yield
    except BaseException as exc:
        transcript = render_session_tree(session)
        env_dir = os.environ.get("CHAT_WORKFLOW_TRANSCRIPT_DIR")
        outdir = Path(env_dir) if env_dir else _DEFAULT_TRANSCRIPT_DIR
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = f"{int(time.time())}-{os.getpid()}"

        files: list[str] = []
        for path in _session_files(session):
            if not path.exists():
                continue
            target = outdir / f"{label}-{stamp}-{path.name}"
            target.write_bytes(path.read_bytes())
            files.append(target.name)

        record = RunRecord(
            test=label,
            status="judge_failed" if judge_result is not None else "error",
            events=(_session_events(session)),
            sessions=session_transcripts(session),
            result=_jsonable(result),
            judge=judge_result.model_dump(mode="json") if judge_result else None,
            error=f"{type(exc).__name__}: {exc}",
            model=getattr(session.state, "model", None) or getattr(session.config, "model", None),
            provider=getattr(session.config, "provider", None),
            tokens=getattr(session.state.usage, "total_tokens", 0),
            duration_s=(time.time() - started_at) if started_at else None,
            prompts=_session_prompts(session),
            files=files,
        )

        tx_path = outdir / f"{label}-{stamp}.txt"
        tx_path.write_text(f"=== CONVERSATION TRANSCRIPT ({label}) ===\n" + transcript + "\n=== END TRANSCRIPT ===\n")
        record_path = outdir / f"{label}-{stamp}.json"
        record_path.write_text(json.dumps(record.to_dict(), indent=2, default=str) + "\n")

        import traceback

        result_section = f"\n=== RESULT ===\n{result!r}\n" if result is not None else ""
        tb_path = outdir / f"{label}-{stamp}-exception.txt"
        tb_path.write_text(
            f"=== EXCEPTION DETAILS ({label}) ===\n"
            + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            + result_section
            + "\n=== END EXCEPTION DETAILS ===\n"
        )

        # A BaseException (timeout, interrupt) must keep its type: unittest
        # records it as an error and continues the suite. Normal exceptions are
        # converted to a compact AssertionError with the transcript path.
        if not isinstance(exc, Exception):
            raise

        # Compact message — preserve original assertion if it's an AssertionError
        if isinstance(exc, AssertionError):
            msg = str(exc)
        else:
            cause = exc
            while cause.__cause__ is not None:
                cause = cause.__cause__
            msg = str(cause) if str(cause) else type(cause).__name__

        raise AssertionError(
            f"{msg}\n[Transcript: {record_path}]\n"
            f"[View: python -m chat_workflow.transcript {record_path} --view delivered]"
            "  # what the judge saw\n"
            f"[View: python -m chat_workflow.transcript {record_path} --view audit]"
            "  # thinking and rejected attempts\n"
            "[How to read: delivered is what the user saw; audit is the record — quote the thinking.]\n"
            f"[Details: {tb_path}]"
        ) from exc


def run_multi_turn_eval(
    model_method: Callable[..., Any],
    method_kwargs: dict[str, Any],
    user_persona: str,
    judge: Callable = llm_judge,
    config: Config | None = None,
    test_name: str | None = None,
    session: Session | None = None,
) -> Any:
    """Run a multi-turn workflow eval with an LLM user bot and optional LLM judge.

    Hands off to the model method (which is an @atomic_workflow_step-decorated
    classmethod), then verifies turn efficiency, runs the judge on the
    conversation transcript, and dumps the transcript on failure.

    Args:
        model_method: The @atomic_workflow_step or @composite_workflow_step classmethod to test
        method_kwargs: Keyword args to pass to model_method. The harness creates
            the root session and runs the step under the session budget.
        user_persona: Persona prompt for the AgentIO user bot. Ignored when
            ``session`` is supplied; the session already has its user channel.
        judge: The judge function. Callable[[dict[str, str], str, Config], JudgeResult].
            The rules are the step's own ``__conversation_rules__``. Defaults to
            llm_judge. Pass None to skip judging.
        config: Config instance. Defaults to make_config().
        session: A consumer session to run in. When omitted, the harness
            creates a root session with an ``AgentIO`` user bot. A supplied
            session may be a child of the session that created the artifact;
            the failure record is written at the tree's root, so it holds both
            the artifact prompt and this conversation.
    """
    # The transcript and usage belong to the Session; no second token counter.
    config = config or make_config()
    # The step's own criteria are the judge's rules. An eval does not invent a
    # second rule set; a missing one is a test bug, not a reason to fall back.
    judge_rules = getattr(model_method, "__conversation_rules__", None)
    rule_count = len(judge_rules) if judge_rules else 0

    # The harness owns the root session and passes it to the step; a session
    # in method_kwargs belongs to a prebuilt harness, not to this run.
    kwargs = {key: value for key, value in method_kwargs.items() if key != "session"}
    # A test's max_turns is the whole-session guard, not a step parameter.
    max_turns = kwargs.pop("max_turns", DEFAULT_SESSION_MAX_TURNS)

    if session is None:
        user_bot = AgentIO(persona_prompt=user_persona, config=config)
        session = make_tools(user_bot, config=config)
        session.budget = TurnBudget(max_turns)
    elif session.budget is None:
        session.budget = TurnBudget(max_turns)

    # The record is the whole tree: a generated conversation may be a child of
    # the session that created the artifact, and the failure must show both.
    record_session = session
    while record_session.parent is not None:
        record_session = record_session.parent

    # Auto-detect unittest test method name from call stack if not provided.
    # Do this before running so failure labels are useful.
    if test_name is None:
        for frame in inspect.stack():
            locals = frame[0].f_locals
            method = locals.get("self")
            if method is not None and hasattr(method, "_testMethodName"):
                test_name = method._testMethodName
                break
        else:
            test_name = model_method.__name__

    started_at = time.time()

    def run_step(*, session: Session) -> Any:
        return model_method(**kwargs, session=session)

    # The closure hides the step's chat flag; carry it so a chat-off top-level
    # step is not greeted or closed.
    run_step._chat = getattr(model_method, "_chat", True)  # type: ignore[attr-defined]  # no class body to declare it

    try:
        # The harness wraps a real workflow step in a session: greet, run, sign
        # off. A plain callable is a harness test double, not a workflow step;
        # wrapping it would need a provider and would test the fake, not the
        # harness.
        if getattr(model_method, "_is_workflow_step", False):
            result = session.run(run_step)
        else:
            result = run_step(session=session)
    except BaseException as exc:
        with capture_on_failure(
            record_session,
            label=test_name or "conversation",
            started_at=started_at,
        ):
            if isinstance(exc, Exception):
                raise AssertionError(f"[workflow failed] {exc}") from exc
            raise
    finally:
        record_eval_tokens(getattr(session.state.usage, "total_tokens", 0))
        record_detached_judge_tokens(session)

    if result is None:
        with capture_on_failure(
            record_session,
            label=test_name or "conversation",
            started_at=started_at,
        ):
            raise AssertionError("[no typed result] workflow returned None")

    recovered = [text for item in session.walk() for kind, text in entries(item.state.messages) if kind == "validation"]
    if recovered:
        print(f"  [recovered] {test_name or 'conversation'}: {len(recovered)} validation correction(s)")

    if not _has_conversation(session):
        with capture_on_failure(
            record_session,
            label=test_name or "conversation",
            result=result,
            started_at=started_at,
        ):
            raise AssertionError("[no conversation] workflow returned a result without any assistant/user turns")

    judge_transcript = render_call_trace(
        session,
        result=result,
        title=model_method.__name__,
    )

    # The judge runs only after the workflow produced a typed result and a
    # non-empty conversation. It is the quality gate, not a substitute for the
    # structural result checks.
    failures: list[JudgeVerdict] = []
    judge_result: JudgeResult | None = None
    if judge is not None:
        if not judge_rules:
            raise TypeError(
                f"'{getattr(model_method, '__name__', model_method)}' has no conversation rules; "
                "the eval judge reads the step's own criteria."
            )
        judged = judge(judge_rules, judge_transcript, config)
        judge_result = judged
        if len(judged.verdicts) != rule_count:
            with capture_on_failure(
                record_session,
                label=test_name or "conversation",
                result=result,
                judge_result=judge_result,
                started_at=started_at,
            ):
                raise AssertionError(f"[judge malformed] expected {rule_count} verdicts, got {len(judged.verdicts)}")
        failures = [verdict for verdict in judged.verdicts if not verdict.passed]

    # Save the human transcript on success too when env var is set
    save_success_transcript(record_session, test_name or "conversation")

    if failures:
        with capture_on_failure(
            record_session,
            label=test_name or "conversation",
            result=result,
            judge_result=judge_result,
            started_at=started_at,
        ):
            raise AssertionError(f"[judge failed] {len(failures)}/{rule_count} rules failed")

    return result
