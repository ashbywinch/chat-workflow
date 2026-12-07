#!/usr/bin/env python3

import unittest
from typing import override
from unittest.mock import Mock

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RunUsage

from chat_workflow import (
    AgentAnswer,
    AgentIntent,
    Continue,
    Failure,
    InvalidResponseError,
    ModelTurn,
    Session,
    SessionLog,
    Success,
    TurnLimitExceededError,
    TurnResult,
    WorkflowStep,
    WorkflowStepFailedError,
)
from chat_workflow.session import UserIO
from tests.conftest import (
    FakeConfig,
    ScriptedModel,
    make_valid_criteria,
    make_workflow_step_config,
)
from workflows.evaluation_criteria import Criterion, EvaluationCriteria


class _ScriptedConversation:
    """A Conversation-protocol fake: it replays outputs and records prompts."""

    def __init__(self, outputs):
        self._outputs = list(outputs)
        self.messages = []
        self.prompts = []
        self.final_turns = []

    def bind_budget(self, budget):
        self._budget = budget

    def send(self, prompt=None, *, final_turn=False, chat_off=False):
        if getattr(self, "_budget", None) is not None:
            self._budget.take()
        self.prompts.append(prompt)
        self.final_turns.append(final_turn)
        index = min(len(self.prompts) - 1, len(self._outputs) - 1)
        output = self._outputs[index]
        if isinstance(output, BaseException):
            raise output
        return ModelTurn(output=output, messages=[], usage=RunUsage())


class _RecordingIO(UserIO):
    """A UserIO that records echoes and repeats one answer."""

    def __init__(self, answer: str = "test response"):
        self.answer = answer
        self.echoes: list[str] = []

    @override
    def display(self, message: str) -> None:
        self.echoes.append(message)

    @override
    def prompt(self, label: str) -> str:
        return self.answer


class _CapturingSession:
    """A Session-protocol fake that captures the workflow a decorator builds."""

    def __init__(self, result):
        self.config = FakeConfig()
        self.state = SessionLog()
        self.instructions = None
        self.io = _RecordingIO()
        self.workflows = []
        self._result = result

    @property
    def device(self):
        return self.io

    def _run_step(self, *, workflow, chat):
        self.workflows.append(workflow)
        return TurnResult[EvaluationCriteria].success(self._result)


def _integration_session(responses, io=None) -> Session:
    """A real Session whose model is a scripted FunctionModel (no network)."""
    config = FakeConfig()
    config.model_client = FunctionModel(ScriptedModel(responses))
    return Session(io=io or _RecordingIO(), state=SessionLog(), config=config)


def _success_payload(result) -> dict:
    return {"intent": "success", "result": result.model_dump()}


class TestWorkflowStep(unittest.TestCase):
    def test_orchestrator_initialization(self):
        orchestrator = WorkflowStep(
            config=make_workflow_step_config(
                max_turns=5,
                model="test-model",
                initial_messages=[{"role": "user", "content": "Initial context: test"}],
            )
        )

        self.assertEqual(orchestrator.turn_count, 0)
        self.assertEqual(orchestrator.max_turns, 5)
        self.assertEqual(orchestrator.model, "test-model")
        self.assertEqual(len(orchestrator.messages), 1)
        from pydantic_ai.messages import UserPromptPart

        initial = orchestrator.messages[0]
        self.assertEqual(initial.kind, "request")
        text = next(part.content for part in initial.parts if isinstance(part, UserPromptPart))
        self.assertIn("Initial context", text)

    def test_process_turn_success(self):
        action = Success[EvaluationCriteria](
            intent=AgentIntent.SUCCESS,
            result=make_valid_criteria(),
        )
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=_ScriptedConversation([action])))

        result = orchestrator.process_turn("Let's create criteria")

        self.assertTrue(result.is_complete)
        self.assertEqual(result.result, make_valid_criteria())
        self.assertEqual(orchestrator.turn_count, 1)

    def test_process_turn_continue(self):
        action = Continue(intent=AgentIntent.CONTINUE, question="What's your budget range?")
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=_ScriptedConversation([action])))

        result = orchestrator.process_turn("Hello")

        self.assertFalse(result.is_complete)
        self.assertEqual(result.message, "What's your budget range?")
        self.assertIsNone(result.result)
        self.assertEqual(orchestrator.turn_count, 1)

    def test_process_turn_failure_raises_exception(self):
        """A failure is final: the step does not get a repair turn."""
        action = Failure(
            intent=AgentIntent.FAILURE,
            message="I don't have enough information to help",
        )
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=_ScriptedConversation([action])))

        with self.assertRaises(WorkflowStepFailedError) as context:
            orchestrator.process_turn("Something vague")

        self.assertIn("I don't have enough information to help", str(context.exception))
        self.assertEqual(orchestrator.turn_count, 1)

    def test_process_turn_failure_transcript_not_duplicated(self):
        """On failure, the conversation transcript must appear exactly once."""
        action = Failure(intent=AgentIntent.FAILURE, message="I don't have enough information")
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=_ScriptedConversation([action])))

        with self.assertRaises(WorkflowStepFailedError) as context:
            orchestrator.process_turn("Something vague")

        error_msg = str(context.exception)
        transcript_count = error_msg.count("CONVERSATION TRANSCRIPT")
        self.assertEqual(
            transcript_count,
            1,
            f"Expected exactly 1 CONVERSATION TRANSCRIPT, found {transcript_count}",
        )

    def test_process_turn_empty_input(self):
        action = Continue(intent=AgentIntent.CONTINUE, question="First question")
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=_ScriptedConversation([action])))

        result = orchestrator.process_turn("")

        self.assertFalse(result.is_complete)
        self.assertEqual(result.message, "First question")

    def test_multi_turn_conversation_sequence(self):
        responses = [
            Continue(intent=AgentIntent.CONTINUE, question="Question 1"),
            Continue(intent=AgentIntent.CONTINUE, question="Question 2"),
            Success[EvaluationCriteria](
                intent=AgentIntent.SUCCESS,
                result=make_valid_criteria(),
            ),
        ]
        orchestrator = WorkflowStep(
            config=make_workflow_step_config(
                max_turns=5,
                conversation=_ScriptedConversation(responses),
            )
        )

        result1 = orchestrator.process_turn("Hello")
        self.assertFalse(result1.is_complete)
        self.assertEqual(result1.message, "Question 1")
        self.assertEqual(orchestrator.turn_count, 1)

        result2 = orchestrator.process_turn("Answer 1")
        self.assertFalse(result2.is_complete)
        self.assertEqual(result2.message, "Question 2")
        self.assertEqual(orchestrator.turn_count, 2)

        result3 = orchestrator.process_turn("Answer 2")
        self.assertTrue(result3.is_complete)
        self.assertEqual(result3.result, make_valid_criteria())
        self.assertEqual(orchestrator.turn_count, 3)

    def test_no_max_turns_never_forces_a_final_turn(self):
        responses = [
            Continue(intent=AgentIntent.CONTINUE, question="Question 1"),
            Continue(intent=AgentIntent.CONTINUE, question="Question 2"),
            Continue(intent=AgentIntent.CONTINUE, question="Question 3"),
            Success[EvaluationCriteria](
                intent=AgentIntent.SUCCESS,
                result=make_valid_criteria(),
            ),
        ]
        conversation = _ScriptedConversation(responses)
        orchestrator = WorkflowStep(
            config=make_workflow_step_config(
                max_turns=None,
                conversation=conversation,
            )
        )

        for answer in ("A1", "A2", "A3"):
            result = orchestrator.process_turn(answer)
            self.assertFalse(result.is_complete)

        result = orchestrator.process_turn("A4")

        self.assertTrue(result.is_complete)
        self.assertEqual(orchestrator.turn_count, 4)
        self.assertFalse(
            any(conversation.final_turns),
            "a step with no turn limit has no final turn to force",
        )

    def test_orchestrator_raises_on_max_turns(self):
        action = Continue(intent=AgentIntent.CONTINUE, question="Another question")
        orchestrator = WorkflowStep(
            config=make_workflow_step_config(
                max_turns=2,
                conversation=_ScriptedConversation([action]),
            )
        )

        result1 = orchestrator.process_turn("A1")
        self.assertFalse(result1.is_complete)
        self.assertEqual(orchestrator.turn_count, 1)

        result2 = orchestrator.process_turn("A2")
        self.assertFalse(result2.is_complete)
        self.assertEqual(orchestrator.turn_count, 2)

        with self.assertRaises(TurnLimitExceededError) as context:
            orchestrator.process_turn("A3")

        self.assertIn("Maximum conversation turns (2) reached", str(context.exception))

    def test_process_turn_propagates_llm_exceptions(self):
        orchestrator = WorkflowStep(
            config=make_workflow_step_config(
                conversation=_ScriptedConversation([ValueError("Validation failed after retries")])
            )
        )

        with self.assertRaises(ValueError):
            orchestrator.process_turn("test")

        self.assertEqual(orchestrator.turn_count, 1)

    def test_invalid_action_raises_exception(self):
        mock_action = Mock()
        mock_action.intent = "invalid_action"
        mock_action.message = "test"
        mock_action.result = None
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=_ScriptedConversation([mock_action])))

        with self.assertRaises(InvalidResponseError) as context:
            orchestrator.process_turn("test")

        self.assertIn("Invalid intent received: invalid_action", str(context.exception))


class TestWorkflowIntegration(unittest.TestCase):
    def test_the_step_frame_records_its_name_inputs_and_output(self):
        session = _integration_session([_success_payload(make_valid_criteria())], io=_RecordingIO("test response"))

        EvaluationCriteria.generate_from_chat(context="test", session=session)

        call = session.state.calls[-1]
        self.assertEqual(call.step, "EvaluationCriteria.generate_from_chat")
        self.assertEqual(call.inputs, {"context": "test"})
        self.assertEqual(call.output, make_valid_criteria())

    def test_a_caller_can_build_the_session(self):
        """Caller can pass io+state+config to build the session themselves."""
        session = _integration_session([_success_payload(make_valid_criteria())], io=_RecordingIO("test response"))

        result = EvaluationCriteria.generate_from_chat(context="test", session=session)

        self.assertIsInstance(result, EvaluationCriteria)

    def test_the_step_passes_tools_to_the_model(self):
        seen: list[str] = []

        def lookup(q: str) -> str:
            """Look a thing up."""
            seen.append(q)
            return "found"

        session = _integration_session(
            [
                ModelResponse(parts=[ToolCallPart("lookup", {"q": "budget"})]),
                _success_payload(make_valid_criteria()),
            ],
            io=_RecordingIO("test response"),
        )

        result = EvaluationCriteria.generate_from_chat(context="test", session=session, tools=[lookup])

        self.assertIsInstance(result, EvaluationCriteria)
        self.assertEqual(seen, ["budget"])

    def test_the_reviewed_workflow_runs_against_a_scripted_model(self):
        from workflows.evaluation_criteria import generate_reviewed_criteria

        session = _integration_session([_success_payload(make_valid_criteria())], io=_RecordingIO("looks good"))

        result = generate_reviewed_criteria(
            context="test context",
            session=session,
        )

        self.assertIsInstance(result, EvaluationCriteria)

    def test_workflow_refinement_loop(self):
        from workflows.evaluation_criteria import generate_reviewed_criteria

        initial_criteria = EvaluationCriteria(
            context="test",
            criteria=[
                Criterion(name="budget", description="Budget", weight=8.0),
                Criterion(name="quality", description="Quality", weight=7.0),
            ],
        )
        refined_criteria = EvaluationCriteria(
            context="test",
            criteria=[
                Criterion(name="budget", description="Budget", weight=8.0),
                Criterion(name="quality", description="Quality", weight=9.0),
            ],
        )
        session = _integration_session(
            [
                _success_payload(initial_criteria),
                _success_payload(refined_criteria),
                _success_payload(refined_criteria),
            ],
            io=_RecordingIO("change quality weight"),
        )

        result = generate_reviewed_criteria(
            context="test context",
            session=session,
        )

        self.assertIsInstance(result, EvaluationCriteria)
        self.assertEqual(result.criteria[1].weight, 9.0)


class TestChatDecoratorTypeVarResolution(unittest.TestCase):
    """Tests for TypeVar resolution in the @chat decorator.

    The 'refine' function in workflows.evaluation_criteria.flows uses a TypeVar with
    'from __future__ import annotations', which causes inspect.signature()
    to return string annotations. The decorator resolution logic must use
    typing.get_type_hints() instead of inspect.signature() to correctly
    match parameter annotations to return type TypeVars.
    """

    def test_refine_decorator_resolves_typevar_to_concrete_type(self):
        """The @chat decorator on refine() resolves the TypeVar to the concrete type."""
        from workflows.evaluation_criteria import Criterion, EvaluationCriteria
        from workflows.evaluation_criteria.refine import refine

        criteria = EvaluationCriteria(
            context="test",
            criteria=[
                Criterion(name="budget", description="Budget constraint", weight=8.0),
                Criterion(name="quality", description="Quality level", weight=7.0),
            ],
        )
        session = _CapturingSession(criteria)

        result = refine(initial_object=criteria, session=session)

        self.assertIsInstance(result, EvaluationCriteria)
        self.assertEqual(len(session.workflows), 1)
        response_model = session.workflows[0].response_model
        self.assertIsNotNone(response_model, "response_model should be set")
        self.assertEqual(response_model, AgentAnswer[EvaluationCriteria])


class TestAutoParamInjection(unittest.TestCase):
    """Tests for automatic parameter injection via the Inputs section."""

    def test_inputs_section_basic_params(self):
        """Params without Annotated metadata show type, name, and value."""
        from chat_workflow.stepprompt import StepPrompt

        def sample(context: str = "", audience: str = "family"):
            pass

        section = StepPrompt(sample, runtime_kwargs={"context": "party"}).inputs_section()

        self.assertIn("## Inputs", section)
        self.assertIn("- context: str — provided", section)
        self.assertIn('"party"', section)

    def test_inputs_section_with_annotated(self):
        """Annotated[T, 'desc'] descriptions appear in the output."""
        from typing import Annotated

        from chat_workflow.stepprompt import StepPrompt

        def sample(
            context: Annotated[str, "The party theme"] = "",
        ):
            pass

        section = StepPrompt(sample, runtime_kwargs={"context": "birthday"}).inputs_section()

        self.assertIn("The party theme", section)
        self.assertIn("- context: str — provided", section)

    def test_inputs_section_excludes_internal(self):
        """tools, io, state, debug are excluded from the section."""
        from chat_workflow.stepprompt import StepPrompt

        def sample(
            context: str = "",
            tools: object = None,
            session: object = None,
            debug: object = None,
        ):
            pass

        section = StepPrompt(sample, runtime_kwargs={"context": "test"}).inputs_section()

        self.assertIn("context", section)
        self.assertNotIn("session", section)
        self.assertNotIn("debug", section)

    def test_inputs_section_shows_a_default_value(self):
        """When a param is not in kwargs, its effective default is shown."""
        from chat_workflow.stepprompt import StepPrompt

        def sample(context: str = "default"):
            pass

        section = StepPrompt(sample).inputs_section()

        self.assertIn("- context: str — provided", section)
        self.assertIn('"default"', section)

    def test_chat_decorator_includes_inputs_section_in_the_prompt(self):
        """The @chat decorator appends the Inputs section to the system prompt."""
        from workflows.evaluation_criteria import Criterion, EvaluationCriteria

        valid_criteria = EvaluationCriteria(
            context="test",
            criteria=[
                Criterion(name="budget", description="Budget constraint", weight=8.0),
                Criterion(name="quality", description="Quality level", weight=7.0),
            ],
        )
        session = _CapturingSession(valid_criteria)

        result = EvaluationCriteria.generate_from_chat(context="birthday ideas", session=session)

        self.assertIsInstance(result, EvaluationCriteria)
        self.assertEqual(len(session.workflows), 1)
        prompt = session.workflows[0]._conversation._prompt
        self.assertIn("## Inputs", prompt)
        self.assertIn("context: str", prompt)
        self.assertNotIn("session", prompt)

    def test_the_opening_leaves_the_first_move_to_the_step(self):
        session = _CapturingSession(make_valid_criteria())

        EvaluationCriteria.generate_from_chat(context="birthday ideas", session=session)

        prompt = session.workflows[0]._conversation._prompt
        self.assertIn(
            "On your first turn, say in one sentence what this step is doing and why",
            prompt,
        )
        self.assertIn("broadly suggest the output", prompt)
        self.assertIn("active listening", prompt)
        self.assertIn("single question per turn", prompt)

    def test_chat_decorator_preserves_inline_interpolation(self):
        """{initial_object.model_dump()} style interpolation still works."""
        from workflows.evaluation_criteria import Criterion, EvaluationCriteria
        from workflows.evaluation_criteria.refine import refine

        criteria = EvaluationCriteria(
            context="test",
            criteria=[
                Criterion(name="budget", description="Budget", weight=8.0),
                Criterion(name="quality", description="Quality", weight=7.0),
            ],
        )
        session = _CapturingSession(criteria)

        result = refine(initial_object=criteria, session=session)

        self.assertIsInstance(result, EvaluationCriteria)
        self.assertEqual(len(session.workflows), 1)
        prompt = session.workflows[0]._conversation._prompt
        self.assertIn("budget", prompt)
        self.assertIn("quality", prompt)
        self.assertIn("## Inputs", prompt)
        self.assertIn("initial_object: ModelType", prompt)


class TestTheStepOnTheTranscript(unittest.TestCase):
    """The step's turns and the transcript are the same conversation."""

    def test_a_continue_then_a_success_are_recorded_in_order(self):
        from chat_workflow.transcript import entries
        from tests.conftest import make_conversation

        conversation = make_conversation(
            [
                {"intent": "continue", "message": "What is the budget?"},
                {"intent": "success", "result": make_valid_criteria().model_dump()},
            ]
        )
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=conversation))

        first = orchestrator.process_turn("I need criteria")
        second = orchestrator.process_turn("About fifty pounds")

        self.assertFalse(first.is_complete)
        self.assertTrue(second.is_complete)
        kinds = [kind for kind, _ in entries(orchestrator.messages)]
        self.assertEqual(kinds, ["user", "assistant", "user", "output"])

    def test_the_session_log_receives_the_transcript_and_usage(self):
        from tests.conftest import make_conversation

        state = SessionLog()
        conversation = make_conversation(
            [{"intent": "success", "result": make_valid_criteria().model_dump()}],
            transcript=state.messages,
            start=0,
        )
        orchestrator = WorkflowStep(config=make_workflow_step_config(conversation=conversation))
        mock_io = Mock()
        mock_io.display = Mock()
        session = Session(io=mock_io, state=state, config=FakeConfig())

        session._run_step(workflow=orchestrator)

        self.assertEqual(len(state.messages), 3)  # request, answer call, return
        self.assertEqual(state.usage.requests, 1)
        self.assertEqual(state.turn_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
