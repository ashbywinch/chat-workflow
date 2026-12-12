from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart

from .config import Config
from .models import Confirmation, TurnResult
from .session_log import SessionLog
from .turn_budget import DEFAULT_SESSION_MAX_TURNS, TurnBudget
from .workflow_step import WorkflowStep


class UserIO:
    """Interface for user interaction (input/output).

    The :class:`Session` uses this to talk to the user.
    """

    def display(self, message: str) -> None: ...
    def prompt(self, label: str) -> str: ...

    # lucidlint: ignore detached-method the base names the instance channel; an implementation supplies the state
    def confirm(self) -> Confirmation:
        """Read the user's typed answer to the proposal just shown.

        The question is part of the proposal turn, so this reads the answer
        only; a channel that shows nothing new is the point, not an omission.
        """
        raise NotImplementedError("UserIO.confirm must be implemented")


def _last_role(messages: list[ModelMessage]) -> str:
    if not messages:
        return ""
    last = messages[-1]
    if isinstance(last, ModelResponse):
        return "assistant"
    if isinstance(last, ModelRequest):
        return "user"
    return ""


@dataclasses.dataclass
class Session:
    """Runtime context passed through a workflow call chain.

    A session is one conversation: the user-visible conversation at the top
    level, or one meeting spawned from inside it. The same class is used at
    every depth. ``state`` holds this session's own transcript; a child does
    not inherit the parent's conversation, and the parent records the child so
    the tree can be rendered and audited.
    """

    io: dataclasses.InitVar[UserIO]
    state: SessionLog
    config: Any = None
    # The session-wide runaway guard. A child shares its parent's budget; the
    # counter is not reset by entering a step.
    budget: TurnBudget | None = None
    parent: Session | None = None
    children: list[Session] = dataclasses.field(default_factory=list)
    # The one flag: the wrapper sets it while this session is being run. The
    # greeting condition is ``not state.messages``, not a second flag.
    active: bool = False
    id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex[:8])
    title: str | None = None
    _io: UserIO = dataclasses.field(init=False, repr=False)

    def __post_init__(self, io: UserIO) -> None:
        self._io = io

    @property
    def device(self) -> UserIO:
        """The user channel: read-only, and not part of the session's data."""
        return self._io

    def spawn(
        self,
        *,
        title: str | None = None,
    ) -> Session:
        """Create a child session: same user, same provider, clean context.

        The child records its own transcript; the parent keeps the child in
        ``children`` so the tree can be rendered and audited. The brief for
        the child is passed as parameters to its step, not as the parent's
        conversation.
        """
        child = Session(
            io=self._io,
            state=SessionLog(),
            config=self.config,
            budget=self.budget,
            parent=self,
            title=title,
        )
        self.children.append(child)
        return child

    @staticmethod
    def _spoken_success(chat: bool, result: Any) -> str | None:
        """The message a chat turn with a result speaks, if any."""
        if not chat:
            return None
        if result.result is None:
            return None
        return result.message or None

    def walk(self) -> Iterator[Session]:
        """This session and every descendant, in spawn order."""
        yield self
        for child in self.children:
            yield from child.walk()

    def child(self, session_id: str) -> Session | None:
        """Find a descendant session by id."""
        return next((item for item in self.walk() if item.id == session_id), None)

    def say(self, text: str) -> None:
        """Speak an assistant turn that the user sees and the transcript keeps."""
        clean = text.removeprefix("\nAssistant: ").strip()
        if not clean:
            return
        self.state.messages.append(ModelResponse(parts=[TextPart(clean)]))
        self.display(f"\nAssistant: {clean}")

    def display(self, text: str) -> None:
        """Show a turn that is already in the transcript, without recording it."""
        self._io.display(text)

    def prompt(self, label: str) -> str:
        """Ask one question and record the question and the answer."""
        self.state.messages.append(ModelResponse(parts=[TextPart(label)]))
        answer = self._io.prompt(label)
        self.state.messages.append(ModelRequest.user_text_prompt(answer))
        return answer

    def run[T](self, step: Callable[..., T]) -> T:
        """Run one step in this session: the session's budget and active flag.

        The step receives this session; its result is the session's final
        result. This is the only public way to run a step in a session.
        """
        if self.budget is None:
            self.budget = TurnBudget(DEFAULT_SESSION_MAX_TURNS)
        self.active = True
        with Config.use(self.config), SessionLog.use(self.state):
            try:
                result = step(session=self)
                self.state.final_result = result
                return result
            finally:
                self.active = False

    def _run_step[TResult](
        self,
        workflow: WorkflowStep[TResult],
        *,
        chat: bool = True,
    ) -> TurnResult[TResult]:
        """Run a workflow step to completion.

        Sends the first user input, then loops over user prompts until the
        workflow signals completion (success or failure). A chat-off workflow
        has no user to ask: its request shape is success/failure only, so it
        produces the result from its inputs within the turn budget.
        """
        result: TurnResult[TResult] | None = None
        # A direct Session.run gets the session guard; a wrapped session was
        # already given it before the greeting and keeps one budget.
        if self.budget is None:
            self.budget = TurnBudget(workflow.max_turns)
        with SessionLog.use(self.state):
            try:
                if not chat:
                    # No user turn to add: the step's docstring is the instruction,
                    # and its output schema has no `continue` to ask with. The
                    # workflow's own turn budget owns the turn limit.
                    result = workflow.process_turn()
                else:
                    first = ""
                    if _last_role(workflow.messages) == "assistant":
                        # The assistant spoke last (a greeting or a composite echo);
                        # the next turn belongs to the user.
                        first = self._io.prompt("\nYou")
                    result = workflow.process_turn(first)
                    while not result.is_complete:
                        self.display(f"\nAssistant: {result.message or ''}")
                        result = workflow.process_turn(self._io.prompt("\nYou"))
            finally:
                self.state.record_step(workflow, result=result)

        assert result is not None
        # A success carries the result, not a message. A caller that supplies
        # one through TurnResult still has it spoken; the framework's own
        # success path does not. A one-shot step has no user to show it to.
        message = self._spoken_success(chat, result)
        if message:
            self.say(message)
        return result
