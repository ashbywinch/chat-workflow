"""SourceRules."""

from __future__ import annotations

from typing import ClassVar

__all__ = ["SourceRules"]


class SourceRules:
    """The fixed facts a generated module is checked against."""

    # Phrases that restate the response protocol. The envelope and Instructor
    # own these; a generated step docstring must describe the conversation.
    PROTOCOL_PHRASES: ClassVar[tuple[str, ...]] = (
        "return json",
        "return only a json",
        "put the user-facing text in",
        "put the text in `message`",
        "never reply with plain text",
        "set `intent`",
        "set intent to",
    )
