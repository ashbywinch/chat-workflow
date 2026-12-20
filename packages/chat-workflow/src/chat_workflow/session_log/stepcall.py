"""StepCall: one step invocation in the session's call tree."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StepCall:
    """One step invocation in the session's call tree.

    Every step — atomic or composite — is a call: its name, the inputs it was
    given, the result it returned, and the calls it made. ``depth`` places it
    in the tree; the depth-0 call is the session's root and owns its result.
    ``start``/``end`` locate the call in the message list; the messages inside
    that span which no child owns are the call's own turns.
    """

    step: str | None = None
    inputs: dict[str, Any] | None = None
    output: Any = None
    chat: bool = True
    # A composite has no conversation of its own, but the lines it says are
    # user-visible turns of the session's conversation.
    composite: bool = False
    depth: int = 0
    parent: int | None = None
    start: int = 0
    end: int = 0
    prompt: str | None = None
    # A file step writes its target before validating it. The path is kept even
    # when validation fails, so a rejected file is preserved for diagnosis.
    files: tuple[Path, ...] = ()
    children: list[int] = field(default_factory=list)
