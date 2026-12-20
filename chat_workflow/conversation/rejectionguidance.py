"""Put the rejection instructions on the rejection, not in the step's prompt."""

from __future__ import annotations

from typing import Any, override

from pydantic import ValidationError
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.output import OutputContext
from pydantic_ai.tools import RunContext

from ..models import Continue, FrameworkMessage

__all__ = ["RejectionGuidance"]


class RejectionGuidance(AbstractCapability[Any]):
    """Attach the correction instructions whenever a result is rejected.

    The prompt does not carry what to do after a rejection; the rejection
    itself does. This capability keeps that instruction with the retry signal
    PydanticAI feeds back to the model.
    """

    @staticmethod
    def _message(error: ValidationError | ModelRetry) -> str:
        if isinstance(error, ModelRetry):
            return error.message
        details: list[str] = []
        for item in error.errors(include_url=False, include_context=False):
            location = ".".join(str(part) for part in item["loc"])
            message = item["msg"]
            details.append(f"{location}: {message}" if location else message)
        return "\n".join(details)

    @classmethod
    def _with_guidance(cls, error: ValidationError | ModelRetry) -> ModelRetry:
        message = cls._message(error)
        return ModelRetry(f"{message}\n\n{FrameworkMessage.REJECTION}")

    @staticmethod
    def _is_continue(output: Any, output_context: OutputContext) -> bool:
        """A continue asks for a follow-up turn; it does not carry a result to correct."""
        call = output_context.tool_call
        return isinstance(output, Continue) or (call is not None and call.tool_name == "continue")

    @override
    async def wrap_output_validate(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: Any,
        handler: Any,
    ) -> Any:
        try:
            return await handler(output)
        except (ValidationError, ModelRetry) as error:
            if self._is_continue(output, output_context):
                raise
            raise self._with_guidance(error) from error

    @override
    async def wrap_output_process(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: Any,
        handler: Any,
    ) -> Any:
        try:
            return await handler(output)
        except ModelRetry as error:
            if self._is_continue(output, output_context):
                raise
            raise self._with_guidance(error) from error
