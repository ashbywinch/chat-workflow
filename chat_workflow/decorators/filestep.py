"""A file step's wiring: what the model returns and where it is checked."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from ..file_artifact import FileOutput, FileResult

__all__ = ["FileStep"]


class FileStep(NamedTuple):
    """A file step's wiring: what the model returns and where it is checked."""

    output_type: Any
    final_output_type: Any
    validator: Callable[..., Any]
    result: FileResult

    @classmethod
    def for_output(cls, file_output: FileOutput) -> FileStep:
        """Wire a file step: its output types, its validator and its result."""
        result = FileResult(file_output)
        return cls(
            output_type=file_output.output_type,
            final_output_type=file_output.final_output_type,
            validator=result.validate,
            result=result,
        )
