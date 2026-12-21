#!/usr/bin/env python3
"""
Common test configuration and fixtures.
"""

import signal
import sys
import time
import unittest
from functools import wraps
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from chat_workflow import (
    Conversation,
    InvalidResponseError,
    TurnResult,
    WorkflowStepConfig,
)
from tests.evalstats import begin_eval, end_eval, write_eval_entry
from workflows.evaluation_criteria import Criterion, EvaluationCriteria

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TimeoutError(Exception):
    """Raised when a test exceeds its timeout."""

    pass


def timeout(seconds: int):
    """
    Decorator that raises TimeoutError if the wrapped function exceeds the timeout.

    Usage:
        @timeout(10)
        def test_something(self):
            ...
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            def handler(signum, frame):
                raise TimeoutError(f"Test timed out after {seconds} seconds")

            # Set the signal handler
            old_handler = signal.signal(signal.SIGALRM, handler)
            signal.alarm(seconds)
            started = time.monotonic()
            tokens = begin_eval()
            skipped = False

            try:
                return func(*args, **kwargs)
            except unittest.SkipTest:
                skipped = True
                raise
            finally:
                # Restore original handler and cancel alarm
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
                try:
                    if not skipped:
                        write_eval_entry(
                            test_name=f"{func.__module__}.{func.__qualname__}",
                            duration_s=time.monotonic() - started,
                        )
                finally:
                    end_eval(tokens)

        return wrapper

    return decorator


class FakeConfig:
    """Lightweight config double for tests. Production uses Config(Path(...))."""

    model = "test-model"
    provider = "test-provider"
    api_base = None
    api_key_env = None
    max_retries = 3
    attempt_timeout_seconds = 20
    request_timeout_seconds = 30
    first_event_timeout_seconds = 10
    debug = False
    extra_headers: dict[str, str] = {}
    temperature: float | None = None
    model_client: Any = None


def make_valid_criteria() -> EvaluationCriteria:
    """Create a standard valid EvaluationCriteria for tests."""
    return EvaluationCriteria(
        context="test context",
        criteria=[
            Criterion(name="budget", description="Budget constraint", weight=8.0),
            Criterion(name="quality", description="Quality level", weight=7.0),
        ],
    )


def _success(action) -> TurnResult:
    """The success callback: a success turn carries its result, not a message."""
    if action.result is None:
        raise InvalidResponseError("SUCCESS intent returned no result")
    return TurnResult[EvaluationCriteria].success(action.result)


def invalid_model(model_cls: type[Any], **fields: Any) -> Any:
    """Instantiate a model that is expected to FAIL validation.

    Tests pass this to ``assertRaises`` with required fields deliberately
    omitted. A static checker cannot tell that omission from a bug, so the
    construction goes through an untyped call and the intent stays at the call
    site.
    """
    return model_cls(**fields)


def make_workflow_step_config(
    response_model_override: type | None = None,
    max_turns: int | None = 10,
    **overrides: Any,
) -> WorkflowStepConfig:
    """Create a standard WorkflowStepConfig for testing."""
    kwargs = dict(
        prompt="Test prompt",
        response_model=response_model_override or EvaluationCriteria,
        max_turns=max_turns,
        on_continue=lambda action: TurnResult[EvaluationCriteria].continuing(action.text),
        on_success=_success,
    )
    kwargs.update(overrides)
    return WorkflowStepConfig(**kwargs)


def text_response(payload: Any) -> ModelResponse:
    """A model response that calls the output tool for *payload*'s intent.

    The answer travels as a tool call: the endpoints behind this model enforce
    a tool's schema and ignore ``response_format``. Each intent is its own
    output tool, so the success tool's arguments have no message field to fill.
    """
    if isinstance(payload, str):
        return ModelResponse(parts=[ToolCallPart("continue", payload)])
    response = payload
    intent = response.get("intent", "continue") if isinstance(response, dict) else "continue"
    if intent == "success":
        response.pop("message", None)
        response.pop("question", None)
    if intent == "continue":
        # The continue is one user-facing message; an old scripted payload may
        # have carried the question in its own field.
        response["message"] = response.get("message") or response.get("question", "")
        response.pop("question", None)
    name = intent if intent in ("continue", "success") else "continue"
    return ModelResponse(parts=[ToolCallPart(name, response)])


class ScriptedModel:
    """A FunctionModel body that replays scripted responses and counts calls.

    An item may be a payload (serialised as the response text), a
    ``ModelResponse`` (for blank or thinking-only responses), or a callable
    returning either. The last item repeats once the script runs out.
    """

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[list[ModelMessage]] = []

    def __call__(self, messages: list[ModelMessage], info: Any) -> ModelResponse:
        del info
        self.calls.append(list(messages))
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        item = self.responses[index]
        if callable(item):
            item = item()
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, ModelResponse):
            return item
        return text_response(item)


def make_conversation(
    responses: list[Any],
    *,
    output_type: type | None = None,
    final_output_type: type | None = None,
    **overrides: Any,
) -> Any:
    """A Conversation on a scripted model: no network, no provider."""
    script = ScriptedModel(responses)
    conversation = Conversation(
        model="scripted-model",
        prompt="Test instructions",
        output_type=output_type or EvaluationCriteria,
        final_output_type=final_output_type or EvaluationCriteria,
        model_client=FunctionModel(script),
        **overrides,
    )
    conversation.script = script  # type: ignore[attr-defined]  # tests read the calls
    return conversation
