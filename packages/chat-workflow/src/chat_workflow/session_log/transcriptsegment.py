"""TranscriptSegment: the message slice an atomic step's conversation occupies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptSegment:
    """The message slice an atomic step's conversation occupies.

    The call frame (:class:`StepCall`) carries the name, inputs and output;
    this record only locates the slice and says whether the step had a user.
    ``call`` is the frame's index in :attr:`SessionLog.calls`.
    """

    start: int
    end: int
    chat: bool = True
    call: int | None = None
