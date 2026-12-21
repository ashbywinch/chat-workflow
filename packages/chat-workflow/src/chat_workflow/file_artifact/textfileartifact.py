"""TextFileArtifact."""

from __future__ import annotations

import re
from typing import ClassVar, override

from .fileartifact import FileArtifact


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
