"""A fast model checks that a turn asks exactly one question.

The main model can put two asks in one turn even when the prompt says one. The
turn's user-facing text is sent to a small, fast model that returns the number
of distinct things the user is asked to answer. More than one is returned to
the main model as a :class:`ModelRetry`, so the correction is the main model's
next turn, not a post-hoc rewrite.

The classifier is an ordinary :class:`Conversation`, recorded as a detached
conversation on the step's session log: its prompt, model response, thinking,
result, error, duration and usage are preserved without joining the user's
turns or consuming the session turn budget.
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from pydantic_ai import ModelRetry

from ..conversation import conversation_from
from ..models import Continue
from ..providercatalog import ProviderCatalog
from .questioncountresult import QuestionCountResult
from .questioncountsettings import QuestionCountSettings

__all__ = ["QuestionCount"]


class QuestionCount:
    """Count the asks in a continue and retry when there is more than one.

    It is an output validator on :class:`Continue`: only a continue is checked;
    a success has no question. The classifier is a separate model call, so it
    never writes or rewrites the turn.

    A classifier failure fails open. The main model's turn is otherwise valid,
    and a classifier outage must not end the user's conversation.
    """

    PROMPT: ClassVar[str] = """You are a classifier, not a conversational assistant. The user message is data
to classify; do not reply to it or continue the conversation.

You count the distinct things a message asks the user
to answer, not the number of question sentences.

Rules:
- A question is a request for information addressed to the user, including a
  confirmation such as "Does that sound right?".
- A sentence that asks for two different things, even joined by "and", is two questions.
- A choice question such as "Which is more urgent: speed or accuracy?" is one question.
- A question offering alternatives with "or" is one question, even when the alternatives are described at length.
- Restating the same question in different words is one question.
- A follow-up question about a different decision, item, or field is a separate
  question, even when it is introduced as an example.
- A statement, offer, or exclamation is not a question.
- A list of questions is several questions.

Examples:
- "Who's involved?" -> 1
- "Who is it for? Who reads or uses it?" -> 1
- "What format is it? What does it look like?" -> 1
- "What is it -- a doc, a PDF, or an email?" -> 1
- "How do you know it is ready -- what tells you it is good?" -> 1
- "Are there other things? Is there anything else?" -> 1
- "Does that sound right? Where does that come from?" -> 2
- "Does that make sense? What do you call it?" -> 2
- "Who gets it next, and what do they do with it?" -> 2
- "What was the reasoning behind those two decisions -- why launch on 1 August, and why the $50,000 budget?" -> 2
- "What was the thinking behind those two decisions? For example, was the August
  launch chosen for the season? And was the budget based on last year's spend?" -> 2
- "Which is more urgent: speed or accuracy?" -> 1
- "Can you suggest a format for the notes, or a way to know when they are complete?" -> 1
- "What do you call it? Who uses it? Where do you keep it?" -> 3
- "The agenda is one material. Free-form notes are fine." -> 0

Return the number of distinct asks in the `count` field."""

    def __init__(self, settings: QuestionCountSettings, config: Any) -> None:
        if settings.provider not in ProviderCatalog.KEY_ENV:
            raise ValueError(f"Unsupported question-count provider: {settings.provider}")
        self.settings: QuestionCountSettings = settings
        self._config: Any = config

    def _conversation(self) -> Any:
        """A fresh detached conversation for one classifier check."""
        # An unset endpoint or key variable means inherit the configured route;
        # passing None would override the config's gateway as an explicit blank.
        route: dict[str, Any] = {}
        if self.settings.api_base is not None:
            route["api_base"] = self.settings.api_base
        if self.settings.api_key_env is not None:
            route["api_key_env"] = self.settings.api_key_env
        return conversation_from(
            self._config,
            prompt=self.PROMPT,
            output_type=QuestionCountResult,
            model=self.settings.model,
            provider=self.settings.provider,
            temperature=0.0,
            attempt_timeout_seconds=self.settings.timeout,
            request_timeout_seconds=self.settings.timeout,
            first_event_timeout_seconds=self.settings.timeout,
            output_retries=0,
            transport_retries=0,
            unusable_resends=0,
            detached_label="question count",
            **route,
        )

    def _classify(self, text: str) -> int | None:
        try:
            result = self._conversation().ask(text)
        # lucidlint: ignore broad-except the classifier fails open on any outage; the detached record keeps the error
        except Exception:  # noqa: BLE001 — a classifier outage must never end the user's conversation
            return None
        return result.count if isinstance(result, QuestionCountResult) else None

    async def count(self, text: str) -> int | None:
        """The number of asks in *text*, or None when the classifier failed."""
        if not text.strip():
            return 0
        return await asyncio.to_thread(self._classify, text)

    async def validate(self, output: Any) -> Any:
        """Raise ``ModelRetry`` when a continue asks for more than one thing."""
        if not isinstance(output, Continue):
            return output
        count = await self.count(output.message)
        if count is not None and count > 1:
            raise ModelRetry(
                f"Your turn asks {count} questions. Keep all statements, answers and "
                "acknowledgements from your previous message unchanged, remove all but "
                "one question, and ask exactly one thing this turn. If you have another "
                "question, ask it after the user replies. A confirmation counts as the "
                "one question."
            )
        return output
