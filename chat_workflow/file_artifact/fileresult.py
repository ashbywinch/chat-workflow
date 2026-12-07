"""FileResult."""

from __future__ import annotations

from typing import Any

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryImage

from ..models import AgentIntent
from .fileartifact import FileArtifact
from .fileoutput import FileOutput


class FileResult:
    """A file step's result: the artifact an answer produced.

    It is a validator, not a constructor. It writes and validates the file
    inside the model's reply, so a rejection is the retry the model sees and
    the framework never acknowledges a file it has not checked.
    """

    def __init__(self, output: FileOutput) -> None:
        self._output: FileOutput = output
        self.artifact: FileArtifact | None = None

    def validate(self, output: Any) -> Any:
        """Validate the file this output produced, for any transport.

        A structured failure carries no file and passes through. The retry the
        rejection asks for is a model request, so the session budget bounds it.
        """
        if isinstance(output, BinaryImage):
            self._build(output.data)
        elif isinstance(output, str):
            self._build(output)
        elif output.intent != AgentIntent.FAILURE:
            content = output.result.content if output.result is not None else ""
            self._build(content)
        return output

    def _build(self, content: str | bytes) -> None:
        try:
            self.artifact = self._output.result(content)
        except Exception as exc:
            raise ModelRetry(self._output.rejection(str(exc))) from exc
