"""SessionLog: accumulates session state across the entire workflow run."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage

from .detachedconversation import DetachedConversation
from .stepcall import StepCall
from .transcriptsegment import TranscriptSegment

if TYPE_CHECKING:
    from ..workflow_step import WorkflowStep


@dataclass
class SessionLog:
    """Accumulates session state across the entire workflow run.

    ``messages`` is the transcript — PydanticAI's message list, thinking, tool
    traffic and retry prompts included — not a hand-built rendering of it.
    ``calls`` is the run's call tree: every step, atomic or composite, with its
    inputs, output and the calls it made. ``segments`` marks the message slice
    each atomic call owns, so the user view can be projected per step instead
    of treating the concatenation as one conversation. ``detached`` holds the
    conversations made beside the transcript — the rule judge — with their own
    message lists, kept out of ``messages`` so they are never replayed.
    ``final_result`` is the depth-0 call's result. ``usage`` is the run's token
    and request total.
    """

    # The log of the step being run. A conversation made without a session
    # argument — the rule judge — records itself here, so a failure is
    # diagnosable from the run's record rather than lost with its list.
    _current: ClassVar[ContextVar[Any]] = ContextVar("chat_workflow_session_log", default=None)

    messages: list[ModelMessage] = field(default_factory=list)
    calls: list[StepCall] = field(default_factory=list)
    segments: list[TranscriptSegment] = field(default_factory=list)
    # Indices of the calls currently running, innermost last.
    open_calls: list[int] = field(default_factory=list)
    usage: RunUsage = field(default_factory=RunUsage)
    model: str = "unknown"  # TODO: this is not type safe
    turn_count: int = 0
    initial_result: Any = None
    final_result: Any = None
    # The rendering each step last had accepted, keyed by the step's qualified
    # name. A later call that returns the same draft closes without asking
    # again: an unchanged draft finishes.
    confirmed: dict[str, str] = field(default_factory=dict)
    # Conversations made beside this transcript, in the order they ran.
    detached: list[DetachedConversation] = field(default_factory=list)

    @classmethod
    def current(cls) -> SessionLog | None:
        """The log of the step being run, or None outside a step."""
        return cls._current.get()

    @classmethod
    @contextmanager
    def use(cls, log: SessionLog):
        """Make *log* the record for conversations made beside it in this step."""
        token = cls._current.set(log)
        try:
            yield log
        finally:
            cls._current.reset(token)

    def detached_conversation(self, label: str) -> DetachedConversation:
        """Open a conversation beside this transcript and return its record.

        The caller writes the conversation's own messages into ``record.messages``;
        the log keeps the record so the audit view and the stored run can render
        it. It is never appended to :attr:`messages`.
        """
        record = DetachedConversation(label=label)
        self.detached.append(record)
        return record

    def open_call(
        self,
        *,
        step: str | None,
        inputs: dict[str, Any] | None,  # lucidlint: ignore record-shape the step's inputs are its parameters
        chat: bool,
        composite: bool = False,
    ) -> int:
        """Open a call frame and return its index in ``calls``.

        The frame nests under the call that is running, if any. A call's depth
        is the size of the open stack, so the depth-0 call is the session's root.
        """
        parent = self.open_calls[-1] if self.open_calls else None
        index = len(self.calls)
        self.calls.append(
            StepCall(
                step=step,
                inputs=inputs,
                chat=chat,
                composite=composite,
                depth=len(self.open_calls),
                parent=parent,
                start=len(self.messages),
            )
        )
        if parent is not None:
            self.calls[parent].children.append(index)
        self.open_calls.append(index)
        return index

    def close_call(
        self,
        index: int,
        *,
        output: Any,
        prompt: str | None = None,
        files: tuple[Path, ...] = (),
    ) -> None:
        """Close a call frame: record its output and result ownership.

        A depth-0 call is the session's root, so its output is the session's
        final result. A nested call leaves ``final_result`` to its root.
        """
        call = self.calls[index]
        call.end = len(self.messages)
        call.output = output
        call.prompt = prompt
        call.files = files
        if self.open_calls and self.open_calls[-1] == index:
            self.open_calls.pop()
        if call.depth == 0:
            self.final_result = output

    def record_step(
        self,
        workflow: WorkflowStep[Any],
        *,
        result: Any = None,
    ) -> None:
        """Close the running atomic call and record its slice and usage.

        The wrapper opens the frame before the turn loop; this closes it with
        the slice the loop wrote and the step's usage. Called directly (outside
        a wrapper), it opens a root frame first, so a hand-run workflow is
        recorded the same way.
        """
        index = self.open_calls[-1] if self.open_calls else None
        if index is None:
            index = self.open_call(
                step=getattr(workflow, "step_name", None),
                inputs=getattr(workflow, "step_inputs", None),
                chat=getattr(workflow, "chat", True),
            )
        call = self.calls[index]
        file_output = getattr(workflow, "file_output", None)
        path = getattr(file_output, "path", None)
        files = (path,) if isinstance(path, Path) and path.exists() else ()
        self.close_call(
            index,
            output=getattr(result, "result", None),
            prompt=getattr(workflow, "prompt", None),
            files=files,
        )
        self.segments.append(
            TranscriptSegment(
                start=call.start,
                end=call.end,
                chat=call.chat,
                call=index,
            )
        )
        self.usage.incr(workflow.usage)
        self.turn_count += workflow.turn_count
        self.model = workflow.model
