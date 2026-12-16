"""A fast model checks that a turn asks exactly one question.

The main model can put two asks in one turn even when the prompt says one. The
turn's user-facing text is sent to a small, fast model that returns the number
of distinct things the user is asked to answer. More than one is returned to
the main model as a :class:`ModelRetry`, so the correction is the main model's
next turn, not a post-hoc rewrite.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, ClassVar, cast

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic_ai import ModelRetry

from .models import Continue
from .providercatalog import ProviderCatalog, ProviderType

__all__ = ["QuestionCount", "QuestionCountSettings"]


@dataclass(frozen=True)
class QuestionCountSettings:
    """Which model counts the asks, and how to reach it."""

    provider: ProviderType = "openrouter"
    model: str = "openrouter/google/gemini-3.5-flash-lite"
    api_key_env: str | None = None
    api_base: str | None = None
    # One short completion; twenty seconds covers a slow gateway under load
    # while still keeping a classifier outage from stalling the conversation.
    timeout: float = 20.0


def _messages(prompt: str, text: str) -> list[ChatCompletionMessageParam]:
    """The chat request body: one system turn, one user turn.

    The shape is the OpenAI SDK's typed dict, not a record this module owns.
    """
    return cast(
        list[ChatCompletionMessageParam],
        [
            {"role": "system", "content": prompt},  # lucidlint: ignore record-shape the SDK wire dict
            {"role": "user", "content": text},  # lucidlint: ignore record-shape the SDK wire dict
        ],
    )


class QuestionCount:
    """Count the asks in a continue and retry when there is more than one.

    It is an output validator on :class:`Continue`: only a continue is checked;
    a success or failure has no question. The classifier is a separate model
    call, so it never writes or rewrites the turn.

    A classifier failure fails open. The main model's turn is otherwise valid,
    and a classifier outage must not end the user's conversation.
    """

    PROMPT: ClassVar[str] = """You count the distinct things a message asks the user
to answer, not the number of question sentences.

Rules:
- A question is a request for information addressed to the user, including a
  confirmation such as "Does that sound right?".
- A sentence that asks for two different things, even joined by "and", is two questions.
- A choice question such as "Which is more urgent: speed or accuracy?" is one question.
- A question offering alternatives with "or" is one question, even when the alternatives are described at length.
- Restating the same question in different words is one question.
- Giving examples inside one question is one question.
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
- "Which is more urgent: speed or accuracy?" -> 1
- "Can you suggest a format for the notes, or a way to know when they are complete?" -> 1
- "What do you call it? Who uses it? Where do you keep it?" -> 3
- "The agenda is one material. Free-form notes are fine." -> 0

Return only the integer count."""

    def __init__(self, settings: QuestionCountSettings, client: Any | None = None) -> None:
        if settings.provider not in ProviderCatalog.KEY_ENV:
            raise ValueError(f"Unsupported question-count provider: {settings.provider}")
        prefix = f"{settings.provider}/"
        self.model: str = settings.model[len(prefix) :] if settings.model.startswith(prefix) else settings.model
        base_url = settings.api_base or ProviderCatalog.OPENAI_COMPATIBLE_BASE_URLS.get(settings.provider)
        self._base_url: str | None = base_url
        self._key_env: str = settings.api_key_env or ProviderCatalog.KEY_ENV[settings.provider]
        self._api_key: str | None = os.getenv(self._key_env)
        self._timeout: float = settings.timeout
        # Tests inject a fake client; production builds one per call so it is
        # bound to the loop that actually uses it.
        self._client: Any | None = client

    async def _ask(self, client: Any, text: str) -> str:
        response = await client.chat.completions.create(
            model=self.model,
            messages=_messages(self.PROMPT, text),
            temperature=0.0,
            max_tokens=8,
        )
        return response.choices[0].message.content or ""

    async def _complete(self, text: str) -> str | None:
        if self._client is not None:
            return await self._ask(self._client, text)
        if not self._api_key:
            return None
        async with AsyncOpenAI(
            base_url=self._base_url,
            api_key=self._api_key,
            timeout=self._timeout,
        ) as client:
            return await self._ask(client, text)

    async def count(self, text: str) -> int | None:
        """The number of asks in *text*, or None when the classifier failed."""
        if not text.strip():
            return 0
        try:
            content = await self._complete(text)
        # lucidlint: ignore broad-except a classifier outage fails open; the turn is otherwise valid
        except Exception:
            return None
        if content is None:
            return None
        match = re.search(r"\b(\d+)\b", content)
        return int(match.group(1)) if match else None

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
