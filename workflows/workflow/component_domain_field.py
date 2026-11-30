"""A single field within a domain artifact."""

from __future__ import annotations

from typing import override

from pydantic import Field

from chat_workflow.rendering import Renderable, RenderContext

__all__ = ["ComponentDomainField"]

class ComponentDomainField(Renderable):
    """A single field within a domain artifact.

    Describes what this field means in the user's world, using their
    terminology — not Python types or data structure names.
    """

    name: str = Field(
        ...,
        description='Field name in domain terms (e.g. "action owner", "decision")',
        min_length=1,
    )

    domain_description: str = Field(
        ...,
        description="What this field means in the user's world",
        min_length=1,
    )

    field_type_hint: str = Field(
        ...,
        description='Domain type hint (e.g. "person name", "date", "multiple action items")',
        min_length=1,
    )

    @override
    def render(self, context: RenderContext) -> str:
        """Say one part of the artifact: its name, meaning, and kind of value."""
        return f"{self.name} — {self.domain_description} ({self.field_type_hint})"
