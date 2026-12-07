"""FileContent."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FileContent(BaseModel):
    """The file content as the model's structured answer."""

    content: str = Field(
        "",
        description=("The complete file content. Leave empty when you edited the file with the file editor tools."),
    )
