"""Replace a response that has no usable content, invisibly."""

from __future__ import annotations

import json
from typing import Any, override

from pydantic_ai import RetryModelRequest
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from .resend import Resend

__all__ = ["ResendUnusable"]


class ResendUnusable(AbstractCapability[Any]):
    """Replace a response that has no usable content, invisibly.

    A provider occasionally answers with thinking only, or stops at the token
    limit before emitting anything. There is nothing to correct and no content
    to keep, so the same request is attempted again: ``RetryModelRequest``
    stays on the same step, adds nothing to the history, and the model never
    learns that an earlier attempt happened.

    One resend is allowed per request step (the attempt number starts at 1), so
    a long tool-using turn gets the same protection on every step rather than
    spending the budget on the first.
    """

    def __init__(self, max_resends: int) -> None:
        self._max_resends: int = max_resends
        self.resends: list[Resend] = []

    @override
    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        if self._max_resends <= 0 or request_context.attempt > self._max_resends:
            return response
        if self._has_usable_content(response):
            return response
        self.resends.append(Resend(cause=self._unusable_cause(response), finish_reason=response.finish_reason))
        raise RetryModelRequest()

    @staticmethod
    def _has_usable_content(response: ModelResponse) -> bool:
        """True when the response carries text or a tool call that was not cut off.

        A thinking-only response is not an answer, and a blank text part carries
        nothing a validator could accept. A response stopped at the token limit is
        not an answer either, even when text precedes the cut: the structured
        output is incomplete, so there is nothing to correct — only a fresh sample
        to take. Anything else the model wrote — even a wrong answer — is usable:
        that is the output retry's job, not this one's.
        """
        if response.finish_reason == "length":
            return False
        calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
        if calls:
            # A call whose arguments are not JSON is an encoding failure, not an
            # answer: measured as `{"response":Got it — a…}` from an endpoint
            # that treats the tool schema as a hint. Correcting it is not the
            # model's job; the same request is sampled again.
            return all(ResendUnusable._arguments_are_object(part) for part in calls)
        text = "".join(part.content for part in response.parts if isinstance(part, TextPart))
        # A stall emits the opening token and then whitespace to the token limit
        # (measured on the gateway: `{"response":` followed by 5,392 lines of
        # newlines). It is no answer, however long the response is.
        negligible = 0.05
        visible = len(text.strip())
        return visible > 0 and visible >= len(text) * negligible

    @staticmethod
    def _arguments_are_object(part: ToolCallPart) -> bool:
        """Whether a tool call's arguments are an object, not raw model prose.

        A tool's arguments are always an object, so anything else — a list, a
        number, unparseable text — is not a call the schema could have produced.
        """
        args = part.args
        if isinstance(args, dict):
            return True
        if not isinstance(args, str):
            return True
        try:
            return isinstance(json.loads(args), dict)
        except ValueError:
            return False

    @staticmethod
    def _unusable_cause(response: ModelResponse) -> str:
        if response.finish_reason == "length":
            return "token limit reached before the answer finished"
        if any(
            isinstance(part, ToolCallPart) and not ResendUnusable._arguments_are_object(part)
            for part in response.parts
        ):
            return "tool arguments were not JSON"
        text = "".join(part.content for part in response.parts if isinstance(part, TextPart))
        negligible = 0.05
        if text and len(text.strip()) < len(text) * negligible:
            return "whitespace instead of an answer"
        if any(isinstance(part, TextPart) for part in response.parts):
            return "blank response"
        return "thinking only, no output"
