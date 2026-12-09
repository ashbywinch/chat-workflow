"""BinaryFileArtifact."""

from __future__ import annotations

from typing import ClassVar, override

from .fileartifact import FileArtifact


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
