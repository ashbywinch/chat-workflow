"""File artifacts: results that are files, not fields in a JSON result.

A structured step returns a Pydantic model and the model fills its fields. A
file step returns a file: the model writes the file content (text or image
bytes), the framework writes it to disk, and the step returns a Pydantic
reference to it. The content never travels as a JSON field, so there is no
escaping and no array framing.
"""

# lucidlint: ignore-file class-module the file-artifact family is one cohesive module

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, ClassVar, Self, override

from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryImage

from .exceptions import ValidationError
from .file_editor import EditorTools, FileEditorTools, StrReplaceEditor
from .mixins import LLMValidated
from .models import AgentAnswer, AgentIntent, FinalAnswer

__all__ = [
    "BinaryFileArtifact",
    "FileArtifact",
    "FileOutput",
    "FileResult",
    "TextFileArtifact",
]


class _JudgePayload(BaseModel):
    """The content and metadata the rule judge reads."""

    path: str
    media_type: str
    description: str
    content: str | None = None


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
    def default_path(
        cls, inputs: dict[str, Any], directory: Path | None = None
    ) -> Path:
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
        """The artifact's content for the rule judge."""
        return _JudgePayload(
            path=str(self.path),
            media_type=self.media_type,
            description=self.description,
        ).model_dump_json(indent=2)


class TextFileArtifact(FileArtifact):
    """A file artifact whose content is text."""

    mode: ClassVar[str] = "text"

    @property
    def text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    @property
    @override
    def content(self) -> str:
        return self.text

    @classmethod
    @override
    def clean_content(cls, content: str) -> str:
        """Take the file content out of a Markdown fence, if the model added one."""
        text = content.strip()
        fenced = re.search(r"```[^\n]*\n(.*?)\n```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1).strip("\n")
        elif text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip("\n")
        return text + "\n" if text and not text.endswith("\n") else text

    @override
    def _judge_payload(self) -> str:
        return _JudgePayload(
            path=str(self.path),
            media_type=self.media_type,
            description=self.description,
            content=self.text,
        ).model_dump_json(indent=2)


class BinaryFileArtifact(FileArtifact):
    """A file artifact whose content is bytes (an image, a workbook, a PDF)."""

    mode: ClassVar[str] = "binary"

    @property
    def data(self) -> bytes:
        return self.path.read_bytes()

    @property
    @override
    def content(self) -> bytes:
        return self.data


class FileResult:
    """A file step's result: the artifact an answer produced.

    It is a validator, not a constructor. It writes and validates the file
    inside the model's reply, so a rejection is the retry the model sees and
    the framework never acknowledges a file it has not checked.
    """

    def __init__(self, output: FileOutput) -> None:
        self._output = output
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
        # lucidlint: ignore broad-except file content validation is the model's correction
        except Exception as exc:
            raise ModelRetry(self._output.rejection(str(exc))) from exc


class FileContent(BaseModel):
    """The file content as the model's structured answer."""

    content: str = Field(
        "",
        description=(
            "The complete file content. Leave empty when you edited the file "
            "with the file editor tools."
        ),
    )


class FileOutput:
    """The file a file step writes, and the transport that captures it."""

    __slots__ = ("artifact_type", "path", "_parts", "_editor", "_tools")

    def __init__(self, *, artifact_type: type[FileArtifact], path: Path) -> None:
        self.artifact_type = artifact_type
        self.path = Path(path)
        self._parts: list[str] = []
        self._editor = StrReplaceEditor(self.path)
        self._tools = FileEditorTools(self._editor, self.path)

    @property
    def mode(self) -> str:
        return self.artifact_type.mode

    @property
    def transport(self) -> str:
        return self.artifact_type.transport

    @property
    def output_type(self) -> type:
        """The model output this file step captures."""
        if self.transport == "structured":
            return AgentAnswer[FileContent]
        if self.mode == "binary":
            return BinaryImage
        return str

    @property
    def final_output_type(self) -> type:
        if self.transport == "structured":
            return FinalAnswer[FileContent]
        return self.output_type

    def result(self, content: str | bytes) -> FileArtifact:
        """The artifact this answer produced.

        A structured answer carries the content. A tool answer writes the file
        through the editor/write tools: the final message is a completion
        signal, not the content, so the file on disk is the result. An empty
        structured answer means the model edited the file and the file stands.
        """
        if self.transport == "tool":
            if self.mode == "text":
                if not self.path.exists():
                    raise ValidationError(
                        f"The file was not created. Use the file editor tools "
                        f"to create {self.path}."
                    )
                return self.artifact_type.load(path=self.path)
            return self.artifact_type.write(self.content(), path=self.path)
        if not content and self.path.exists():
            return self.artifact_type.load(path=self.path)
        return self.artifact_type.write(content, path=self.path)

    def rejection(self, message: str) -> str:
        """The rejection the model receives, with the editor hint for text."""
        if self.mode != "text":
            return message
        if self.transport == "tool":
            return (
                message
                + f"\n\nThe file is at {self.path}. Use the file editor tools "
                "(`view_file`, `create_file`, `replace_in_file`, "
                "`insert_in_file`, `undo_edit`) to inspect and edit it, then "
                "reply `done`."
            )
        return (
            message
            + f"\n\nThe file is at {self.path}. Use the file editor tools "
            "(`view_file`, `create_file`, `replace_in_file`, `insert_in_file`, "
            "`undo_edit`) to inspect and edit it, then return success with an "
            "empty content."
        )

    def reset(self) -> None:
        self._parts = []
        self._editor.reset()

    def append(self, content: str) -> None:
        self._parts.append(content)

    @property
    def received(self) -> bool:
        return bool(self._parts)

    def content(self) -> str:
        return "".join(self._parts)

    def tool(self) -> Any:
        """The write tool the model calls with the file content."""

        def write_file(content: str) -> str:
            """Write the complete file content.

            Call once with the whole file; include every line and its newline.
            """
            self._parts = [content]
            return f"wrote {len(content)} characters"

        return write_file

    def editor_tools(self) -> EditorTools:
        """The editor tools bound to this file, one per action."""
        return self._tools.all()

    def prompt_instructions(self) -> str:
        path = f"The file is at {self.path}."
        if self.transport == "structured":
            return (
                path
                + " Return the complete file content in the `content` field of "
                "the success result. If the file is rejected, use the file "
                "editor tools to inspect and edit it, then return success with "
                "an empty content."
            )
        if self.transport == "tool":
            if self.mode == "text":
                return (
                    path
                    + " Create and edit the file with the file editor tools "
                    "(`view_file`, `create_file`, `replace_in_file`, "
                    "`insert_in_file`, `undo_edit`). When it is correct, reply "
                    "`done`. The file on disk is the result; do not return its "
                    "contents in your answer."
                )
            return (
                path
                + " Call the `write_file` tool once with the complete file "
                "content. Include every line and its newline; do not split the "
                "file or put it in a message. When it is complete, reply "
                "`done`. The file on disk is the result."
            )
        return (
            path
            + " Return the complete contents of the file as your answer and "
            "nothing else. Do not return JSON, an intent, a message, or a "
            "Markdown fence. Use the file editor tools to create, inspect, or "
            "repair the file; when it is correct, return its complete contents."
        )
