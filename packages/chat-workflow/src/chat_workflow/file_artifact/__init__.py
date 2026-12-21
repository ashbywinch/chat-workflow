"""File artifacts: results that are files, not fields in a JSON result.

A structured step returns a Pydantic model and the model fills its fields. A
file step returns a file: the model writes the file content (text or image
bytes), the framework writes it to disk, and the step returns a Pydantic
reference to it. The content never travels as a JSON field, so there is no
escaping and no array framing.
"""

from __future__ import annotations

from .binaryfileartifact import BinaryFileArtifact
from .fileartifact import FileArtifact
from .filecontent import FileContent as FileContent
from .fileoutput import FileOutput
from .fileresult import FileResult
from .textfileartifact import TextFileArtifact

__all__ = [
    "BinaryFileArtifact",
    "FileArtifact",
    "FileOutput",
    "FileResult",
    "TextFileArtifact",
]
