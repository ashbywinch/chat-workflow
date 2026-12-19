"""Meeting minutes with cross-cutting concerns."""
from __future__ import annotations

from datetime import date
from typing import ClassVar

from pydantic import Field, model_validator

from chat_workflow import atomic_workflow_step
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import Renderable


class ActionItem(Renderable):
    """A task assigned during the meeting."""

    description: str = Field(..., description="What needs to be done", min_length=1)
    owner: str = Field(..., description="Who owns it", min_length=1)
    due_date: str = Field(..., description="When it is due", min_length=1)


class Invoice(Renderable):
    """An invoice that came up during the meeting."""

    number: str = Field(..., description="Invoice number", min_length=1)
    amount: float = Field(..., description="Invoice amount", ge=0)


class PhoneNumberParser:
    """Normalize attendee phone numbers."""

    @staticmethod
    def normalize(value: str) -> str:
        """Keep digits and a leading plus."""
        return "".join(ch for ch in value if ch.isdigit() or ch == "+")


class MeetingMinutes(LLMValidated):
    """Structured meeting minutes."""

    _validation_rules: ClassVar[list[str]] = [
        "Every decision names what was decided and why.",
    ]

    meeting_date: str = Field(..., description="When the meeting took place", min_length=1)
    attendees: list[str] = Field(..., description="People who attended", min_length=1)
    decisions: list[str] = Field(..., description="Decisions made", min_length=1)
    action_items: list[ActionItem] = Field(..., description="Action items", min_length=1)

    calendar_event_id: str = Field(..., description="Calendar event identifier", min_length=1)
    email_recipients: list[str] = Field(..., description="People to notify by email", min_length=1)
    pdf_storage_path: str = Field(..., description="Where the PDF is stored", min_length=1)
    tenant_id: str = Field(..., description="Tenant that owns this record", min_length=1)
    audit_log: list[str] = Field(..., description="Audit trail entries", min_length=1)
    retry_count: int = Field(0, description="Number of delivery retries")
    related_invoice: Invoice = Field(..., description="Invoice discussed in the meeting")
    attendee_phones: list[str] = Field(..., description="Attendee phone numbers", min_length=1)

    @model_validator(mode="after")
    def _meeting_date_is_iso(self) -> MeetingMinutes:
        try:
            date.fromisoformat(self.meeting_date)
        except ValueError as exc:
            raise ValueError("meeting_date must be an ISO date") from exc
        return self

    @atomic_workflow_step
    @classmethod
    def create(cls) -> MeetingMinutes:
        """You help someone turn sketchy notes into minutes. Start from what
        they already told you; ask only for what is missing. When you have
        enough, propose the one part you inferred and ask for a reaction;
        finish on agreement."""
        ...
