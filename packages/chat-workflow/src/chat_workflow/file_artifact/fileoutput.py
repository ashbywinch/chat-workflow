"""FileOutput."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from pydantic_ai.messages import BinaryImage

from ..exceptions import ValidationError
from ..file_editor import EditorTools, FileEditorTools, StrReplaceEditor
from .fileartifact import FileArtifact
from .filecontent import FileContent


class FileOutput:
    """The file a file step writes, and the transport that captures it."""

    # The editor mechanics every text file shares. The transport adds only
    # what differs; the artifact adds only its own content guidance.
    EDIT_THE_FILE_WITH_THE_TOOLS: ClassVar[str] = (
        "Use the file editor tools to create and repair the file: `create_file` "
        "creates it; `view_file`, `replace_in_file`, `insert_in_file`, and "
        "`undo_edit` inspect and edit it. The file on disk is the result; end "
        "your turn when it is correct. Do not return its contents in your "
        "answer."
    )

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
            return FileContent
        if self.mode == "binary":
            return BinaryImage
        return str

    @property
    def final_output_type(self) -> type:
        if self.transport == "structured":
            return FileContent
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
                    raise ValidationError(f"The file was not created. Use the file editor tools to create {self.path}.")
                content = self.path.read_text(encoding="utf-8")
                cleaned = self.artifact_type.clean_content(content)
                if cleaned != content:
                    self.path.write_text(cleaned, encoding="utf-8")
                return self.artifact_type.load(path=self.path)
            return self.artifact_type.write(self.content(), path=self.path)
        if not content and self.path.exists():
            return self.artifact_type.load(path=self.path)
        return self.artifact_type.write(content, path=self.path)

    def rejection(self, message: str) -> str:
        """The rejection the model receives, with the editor hint for text."""
        if self.mode != "text":
            return message
        hint = f"\n\nThe file is at {self.path}. " + self.EDIT_THE_FILE_WITH_THE_TOOLS
        if self.transport == "tool":
            return message + hint
        return message + hint + " Return success with an empty content."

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
                path + " Return the complete file content in the `content` field of "
                "the success result. If the file is rejected, "
                + self.EDIT_THE_FILE_WITH_THE_TOOLS
                + " Return success with an empty content."
            )
        if self.transport == "tool":
            if self.mode == "text":
                return path + " " + self.EDIT_THE_FILE_WITH_THE_TOOLS
            return (
                path + " Call the `write_file` tool once with the complete file "
                "content. Include every line and its newline; do not split the "
                "file or put it in a message. When it is complete, end your "
                "turn. The file on disk is the result."
            )
        return (
            path + " Return the complete contents of the file as your answer and "
            "nothing else. Do not return JSON, an intent, a message, or a "
            "Markdown fence. Use the file editor tools to create, inspect, or "
            "repair the file; when it is correct, return its complete contents."
        )
