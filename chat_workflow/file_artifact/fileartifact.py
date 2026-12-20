"""FileArtifact."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, ClassVar, Self, override

from pydantic import ValidationError as PydanticValidationError

from ..exceptions import ValidationError
from ..mixins import LLMValidated
from .judgepayload import JudgePayload


class FileArtifact(LLMValidated):
    """A result whose artifact is a file on disk.

    The file content is the model's whole response. The artifact carries the
    path and metadata; the content is read from disk. A subclass declares the
    file's extension and media type, its filename convention, and any content
    validation. ``_validation_rules`` on the subclass judge the file content,
    not the metadata.
    """

    path: Path
    size: int = 0
    sha256: str = ""
    description: str = ""

    extension: ClassVar[str] = ""
    media_type: ClassVar[str] = "application/octet-stream"
    mode: ClassVar[str] = "text"
    transport: ClassVar[str] = "text"
    # Format-specific instructions appended to the file-output prompt.
    content_instructions: ClassVar[str] = ""
    _validation_rules_heading: ClassVar[str] = "File content rules"

    @property
    def content(self) -> str | bytes:
        """The file content."""
        return self.path.read_bytes()

    @classmethod
    # lucidlint: ignore record-shape the step inputs are arbitrary per function
    def filename(cls, inputs: dict[str, Any]) -> str:
        """The filename this artifact gets from the step's inputs."""
        return f"{cls.__name__.lower()}{cls.extension}"

    @classmethod
    # lucidlint: ignore record-shape the step inputs are arbitrary per function
    def default_path(cls, inputs: dict[str, Any], directory: Path | None = None) -> Path:
        return (directory or Path.cwd()) / cls.filename(inputs)

    @classmethod
    def clean_content(cls, content: str) -> str:
        """The content as stored: the model's response, cleaned of transport."""
        return content

    @classmethod
    def validate_content(cls, content: str | bytes) -> str | None:
        """A deterministic content check; return the error, or None."""
        return None

    @classmethod
    def write(
        cls,
        content: str | bytes,
        *,
        path: Path,
        description: str = "",
    ) -> Self:
        """Write the content and return the artifact.

        The constructor runs the artifact's deterministic and judged rules, so
        a rejected file raises before the caller sees the artifact.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            content = cls.clean_content(content)
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)
        data = path.read_bytes()
        try:
            return cls(
                path=path,
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                description=description or (cls.__doc__ or "").strip(),
            )
        except PydanticValidationError as exc:
            raise ValidationError(str(exc)) from exc

    @classmethod
    def load(cls, *, path: Path) -> Self:
        """Construct the artifact from a file the model edited."""
        data = Path(path).read_bytes()
        try:
            return cls(
                path=Path(path),
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                description=(cls.__doc__ or "").strip(),
            )
        except PydanticValidationError as exc:
            raise ValidationError(str(exc)) from exc

    @override
    def validate_deterministic_rules(self) -> None:
        """Run the artifact's content check before the LLM judge."""
        error = self.validate_content(self.content)
        if error:
            raise ValidationError(error)

    @override
    def _judge_payload(self) -> str:
        """The artifact's content for the rule judge.

        Text content travels with its metadata; binary content does not, so
        the judge names the file and reads it if it needs to.
        """
        content = self.content
        return JudgePayload(
            path=str(self.path),
            media_type=self.media_type,
            description=self.description,
            content=content if isinstance(content, str) else None,
        ).model_dump_json(indent=2)
