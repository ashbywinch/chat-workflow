"""One call of a workflow step: its prompt and its conversation wiring."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..config import Config
from ..confirmation import ConfirmationContext
from ..conversation import Conversation
from ..exceptions import WorkflowStepFailedError
from ..failurereason import FailureReason
from ..file_artifact import FileArtifact, FileOutput
from ..models import Success, TurnResult
from ..streamingdebug import StreamingDebug
from ..turn_budget import DEFAULT_SESSION_MAX_TURNS, TurnBudget
from ..types_meta import resolve_return_type
from ..workflow_step import WorkflowStep
from ..workflow_step_config import WorkflowStepConfig
from .filestep import FileStep
from .innermodel import inner_model
from .promptbuilder import build_prompt
from .stepcall import StepCall
from .steppolicy import StepPolicy

__all__ = ["StepDefinition"]


class StepDefinition:
    """One call of a workflow step: its function, result and conversation wiring.

    A definition is built for one call. It owns the call's function and
    arguments, the resolved return type, the file output and the decorator's
    options. The prompt and the conversation are methods on that state, not
    free functions reading it from parameters.
    """

    def __init__(self, call: StepCall, policy: StepPolicy) -> None:
        self.call: StepCall = call
        self.policy: StepPolicy = policy
        self.raw_function: Callable[..., Any] = (
            call.function.__func__ if isinstance(call.function, classmethod) else call.function
        )
        self.return_type: Any = resolve_return_type(self.raw_function, call.function, call.args, call.kwargs)
        self.file_output: FileOutput | None = self._file_output(call.output_path)
        self.step_inputs: dict[str, Any] = dict(call.kwargs)

    def run(self) -> Any:
        """Run the step and return its typed result."""
        if self.return_type is None or not self._is_result_model(self.return_type):
            raise TypeError(
                f"@atomic_workflow_step function '{self.call.function.__name__}' return type resolves "
                f"to '{self.return_type}' which is not a Pydantic model or "
                "a list of one"
            )

        prompt = self.prompt()
        session = self.call.session
        if getattr(session, "budget", None) is None:
            # A step called directly, outside `Session.run`, owns the
            # session's runaway guard. Steps do not declare a limit.
            session.budget = TurnBudget(DEFAULT_SESSION_MAX_TURNS)

        if self.call.debug is None and session.config.debug:
            self.call.debug = StreamingDebug()

        workflow = self._workflow(prompt)
        self._attach_result_validator(workflow)
        state = session.state
        # Open the frame immediately before the turn loop, so a setup
        # failure leaves no dangling call. The loop's own recorder closes
        # it; a depth-0 call becomes the session's result.
        state.open_call(
            step=self.call.function.__qualname__,
            inputs=self.step_inputs,
            chat=self.policy.chat,
        )
        with Config.use(session.config):
            result = session._run_step(workflow=workflow, chat=self.policy.chat)
        state.initial_result = result

        if result.result is None:
            raise WorkflowStepFailedError("Workflow step completed but no result was produced")

        return result.result

    def prompt(self) -> str:
        """Build the step's prompt from the step, its rules and the default texts."""
        # The same criteria, rendered for the agent to see — disclosure, not instructions.
        return build_prompt(
            self.raw_function,
            self.call.kwargs,
            return_type=self.return_type,
            conversation_rules=self.policy.conversation_rules,
            chat=self.policy.chat,
            step_config=self.policy.step_config,
            file_output=self.file_output,
        )

    @staticmethod
    def _is_result_model(return_type: Any) -> bool:
        """True for a Pydantic model, a list of one, or plain text."""
        if return_type is str:
            return True
        inner = inner_model(return_type)
        return isinstance(inner, type) and issubclass(inner, BaseModel)

    @staticmethod
    def _is_file_artifact(return_type: Any) -> bool:
        """True when the step returns a file rather than a JSON result."""
        inner = inner_model(return_type)
        return isinstance(inner, type) and issubclass(inner, FileArtifact)

    def _file_output(self, output_path: Any) -> FileOutput | None:
        """The file sink when the step returns a file artifact."""
        if not self._is_file_artifact(self.return_type):
            return None
        if self.policy.chat:
            raise TypeError(
                f"File step '{self.call.function.__name__}' must be chat=False: a file step "
                "writes one content, it does not hold a conversation."
            )
        artifact_type = inner_model(self.return_type)
        path = Path(output_path) if output_path is not None else artifact_type.default_path(self.call.kwargs)
        return FileOutput(artifact_type=artifact_type, path=path)

    def _workflow(self, prompt: str) -> WorkflowStep:
        """Create and configure a WorkflowStep on the session's transcript.

        A chat-on step is one turn in the session's conversation, so it starts from
        that transcript. A chat-off step (a greeting, a closing, a one-shot
        generation) has no user conversation of its own: its inputs are its
        parameters, and replaying the session would invite it to answer the
        conversation again.
        """
        call = self.call
        session = call.session
        budget = getattr(session, "budget", None) or TurnBudget(DEFAULT_SESSION_MAX_TURNS)
        start = len(session.state.messages)
        file_step = FileStep.for_output(self.file_output) if self.file_output is not None else None
        if file_step is not None:
            output_type = file_step.output_type
            final_output_type = file_step.final_output_type
        else:
            output_type = self.return_type
            final_output_type = self.return_type
        step_tools = list(call.tools)
        if self.file_output is not None:
            if self.file_output.artifact_type.mode == "text":
                step_tools.extend(self.file_output.editor_tools())
            elif self.file_output.transport == "tool":
                step_tools.append(self.file_output.tool())

        conversation = Conversation(
            model=session.config.model,
            provider=session.config.provider,
            prompt=prompt,
            output_type=output_type,
            final_output_type=final_output_type,
            # The step sees only its own turns; the session transcript is the log.
            messages=[],
            transcript=session.state.messages,
            start=start,
            api_base=session.config.api_base,
            api_key_env=session.config.api_key_env,
            # A file rejection is a session turn, taken by the output function;
            # the session budget is the bound, not the provider's retry counter.
            output_retries=(
                sys.maxsize if self.file_output is not None else getattr(session.config, "max_retries", 2)
            ),
            # A tool-written file's final message is a completion signal; an empty
            # message is not "no answer" when the file on disk is the result.
            unusable_resends=(0 if self.file_output is not None and self.file_output.transport == "tool" else 1),
            transport_retries=getattr(session.config, "max_retries", 2),
            attempt_timeout_seconds=getattr(
                session.config, "attempt_timeout_seconds", Conversation.DEFAULT_ATTEMPT_TIMEOUT_SECONDS
            ),
            request_timeout_seconds=getattr(
                session.config, "request_timeout_seconds", Conversation.DEFAULT_REQUEST_TIMEOUT_SECONDS
            ),
            first_event_timeout_seconds=getattr(
                session.config, "first_event_timeout_seconds", Conversation.DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS
            ),
            extra_headers=getattr(session.config, "extra_headers", None),
            temperature=getattr(session.config, "temperature", None),
            # Every step reasons; the conversation supplies the gateway's effort.
            thinking=True,
            # A scripted model for tests; production leaves this None and builds
            # the real one from the provider fields above.
            model_client=getattr(session.config, "model_client", None),
            tools=step_tools,
            deps=call.deps,
            output_validator=file_step.validator if file_step else None,
            question_validator=getattr(session.config, "question_validator", None),
            failure_validator=FailureReason.validate_output,
            budget=budget,
            file_mode=(self.file_output is not None and self.file_output.transport != "structured"),
        )

        return WorkflowStep(
            config=WorkflowStepConfig(
                prompt=prompt,
                response_model=output_type,
                final_response_model=final_output_type,
                max_turns=budget.max_turns,
                budget=budget,
                step_name=call.function.__qualname__,
                step_inputs=self.step_inputs,
                initial_messages=None,
                on_continue=self._on_continue,
                on_success=self._on_success,
                on_failure=self._on_failure,
                debug=call.debug,
                model=session.config.model,
                provider=session.config.provider,
                api_base=session.config.api_base,
                api_key_env=session.config.api_key_env,
                transport_retries=getattr(session.config, "max_retries", 2),
                attempt_timeout_seconds=getattr(
                    session.config, "attempt_timeout_seconds", Conversation.DEFAULT_ATTEMPT_TIMEOUT_SECONDS
                ),
                request_timeout_seconds=getattr(
                    session.config, "request_timeout_seconds", Conversation.DEFAULT_REQUEST_TIMEOUT_SECONDS
                ),
                first_event_timeout_seconds=getattr(
                    session.config, "first_event_timeout_seconds", Conversation.DEFAULT_FIRST_EVENT_TIMEOUT_SECONDS
                ),
                extra_headers=getattr(session.config, "extra_headers", None),
                temperature=getattr(session.config, "temperature", None),
                conversation=conversation,
                confirmation=ConfirmationContext(
                    io=session.device,
                    confirmed=session.state.confirmed,
                    key=self.raw_function.__qualname__,
                    result_type=self.return_type,
                ),
                file_output=self.file_output,
                file_result=file_step.result if file_step else None,
                chat_on_retry=self.policy.chat_on_retry,
            ),
            chat=self.policy.chat,
        )

    def _on_continue(self, response: Any) -> TurnResult[Any]:
        return TurnResult[self.return_type].continuing(response.text)

    @staticmethod
    def _on_success(response: Success[Any]) -> TurnResult[Any]:
        return TurnResult[Any].success(response.result)

    @staticmethod
    def _on_failure(response: Any) -> WorkflowStepFailedError:
        return WorkflowStepFailedError(response.message)

    def _attach_result_validator(self, workflow: WorkflowStep) -> None:
        """Attach the deterministic result check the step declares."""
        if self.policy.result_validator is not None:
            workflow.result_validator = self.policy.result_validator
