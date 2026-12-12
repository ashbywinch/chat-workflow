#!/usr/bin/env python3
import unittest

from chat_workflow import (
    AgentIntent,
    Session,
    SessionLog,
    TurnLimitExceededError,
    TurnResult,
    WorkflowStep,
    WorkflowStepConfig,
    WorkflowStepFailedError,
)
from chat_workflow.session import UserIO
from chat_workflow.turn_budget import TurnBudget
from tests.conftest import timeout
from tests.evals.helpers import eval_timeout, make_config
from workflows.evaluation_criteria import EvaluationCriteria

_CONFIG = make_config()


def _continuing(action) -> TurnResult:
    return TurnResult[EvaluationCriteria].continuing(action.message or "")


def _success(action) -> TurnResult:
    if action.result is None:
        raise WorkflowStepFailedError("SUCCESS intent returned no result")
    return TurnResult[EvaluationCriteria].success(action.result)


def _failure(action) -> WorkflowStepFailedError:
    return WorkflowStepFailedError(action.message or "No reason given")


class MockIO(UserIO):
    def __init__(self, responses):
        self.responses = list(responses)
        self.outputs = []

    def display(self, message: str) -> None:
        self.outputs.append(message)

    def prompt(self, label: str) -> str:
        if self.responses:
            return self.responses.pop(0)
        return ""


class TestRealAPI(unittest.TestCase):
    @timeout(eval_timeout(_CONFIG))
    def test_call_llm_returns_valid_action(self):
        orchestrator = WorkflowStep(
            config=WorkflowStepConfig(
                prompt=(
                    "You are a helpful assistant that creates evaluation criteria. "
                    "When you use the success tool, you MUST include a criterion "
                    "named 'budget' (lowercase). Use the continue tool to ask "
                    "questions, the success tool to return criteria, and the "
                    "failure tool if unable to help. The success tool carries "
                    "only the result."
                ),
                response_model=EvaluationCriteria,
                max_turns=5,
                model=_CONFIG.model,
                provider=_CONFIG.provider,
                api_base=_CONFIG.api_base,
                api_key_env=_CONFIG.api_key_env,
                transport_retries=_CONFIG.max_retries,
                attempt_timeout_seconds=_CONFIG.attempt_timeout_seconds,
                request_timeout_seconds=_CONFIG.request_timeout_seconds,
                first_event_timeout_seconds=_CONFIG.first_event_timeout_seconds,
                initial_messages=[
                    {
                        "role": "user",
                        "content": "Create criteria for choosing a birthday gift. My budget is $50.",
                    }
                ],
                on_continue=_continuing,
                on_success=_success,
                on_failure=_failure,
            )
        )

        action = orchestrator._call_llm()

        if action.intent in [AgentIntent.CONTINUE, AgentIntent.FAILURE]:
            self.assertIsNotNone(action.message)
            self.assertTrue(len(action.message) > 0)

        if action.intent == AgentIntent.SUCCESS:
            self.assertIsNotNone(action.result)
            self.assertGreaterEqual(len(action.result.criteria), 2)
            has_budget = any(c.name.lower() == "budget" for c in action.result.criteria)
            self.assertTrue(
                has_budget,
                f"Criteria must include 'budget'. Found: {[c.name for c in action.result.criteria]}",
            )

        action = orchestrator._call_llm()

        if action.intent in [AgentIntent.CONTINUE, AgentIntent.FAILURE]:
            self.assertIsNotNone(action.message)
            self.assertTrue(len(action.message) > 0)

        if action.intent == AgentIntent.SUCCESS:
            self.assertIsNotNone(action.result)
            self.assertGreaterEqual(len(action.result.criteria), 2)
            has_budget = any(c.name.lower() == "budget" for c in action.result.criteria)
            self.assertTrue(
                has_budget,
                f"Criteria must include 'budget'. Found: {[c.name for c in action.result.criteria]}",
            )

    @timeout(eval_timeout(_CONFIG))
    def test_multi_turn_conversation_with_real_llm(self):
        mock_io = MockIO(
            [
                "Around $50 for the budget",
                "For a 7-year-old who likes science",
                "Safety is important",
                "That's all, please finalize with budget criterion",
            ]
        )

        criteria = EvaluationCriteria.generate_from_chat(
            context="choosing a birthday gift",
            session=Session(io=mock_io, state=SessionLog(), config=_CONFIG),
        )

        self.assertIsInstance(criteria, EvaluationCriteria)
        self.assertGreaterEqual(len(criteria.criteria), 2)
        has_budget = any(c.name.lower() == "budget" for c in criteria.criteria)
        self.assertTrue(
            has_budget,
            f"Criteria must include 'budget'. Found: {[c.name for c in criteria.criteria]}",
        )

    @timeout(eval_timeout(_CONFIG))
    def test_direct_workflow_step_with_real_llm(self):
        orchestrator = WorkflowStep(
            config=WorkflowStepConfig(
                prompt=(
                    "You are a helpful assistant for creating evaluation criteria. "
                    "When you use the success tool, you MUST include a criterion "
                    "named 'budget' (lowercase). Use the continue tool to ask "
                    "questions, the success tool to return criteria, and the "
                    "failure tool if unable to help. The success tool carries "
                    "only the result."
                ),
                response_model=EvaluationCriteria,
                max_turns=3,
                model=_CONFIG.model,
                provider=_CONFIG.provider,
                api_base=_CONFIG.api_base,
                api_key_env=_CONFIG.api_key_env,
                transport_retries=_CONFIG.max_retries,
                attempt_timeout_seconds=_CONFIG.attempt_timeout_seconds,
                request_timeout_seconds=_CONFIG.request_timeout_seconds,
                first_event_timeout_seconds=_CONFIG.first_event_timeout_seconds,
                initial_messages=[
                    {
                        "role": "user",
                        "content": "I want to evaluate coffee makers. Budget is $200.",
                    }
                ],
                on_continue=_continuing,
                on_success=_success,
                on_failure=_failure,
            )
        )

        result = orchestrator.process_turn("")

        self.assertIsInstance(result, TurnResult)
        if result.is_complete:
            self.assertIsNone(result.message)
            self.assertIsInstance(result.result, EvaluationCriteria)
        else:
            self.assertIsNotNone(result.message)
            self.assertTrue(result.message)
            self.assertIsNone(result.result)

        if result.result:
            self.assertIsInstance(result.result, EvaluationCriteria)
            self.assertGreaterEqual(len(result.result.criteria), 2)
            self.assertTrue(
                any(c.name.lower() == "budget" for c in result.result.criteria),
                f"Criteria must include 'budget'. Found: {[c.name for c in result.result.criteria]}",
            )

    @timeout(eval_timeout(_CONFIG))
    def test_conversation_flow_with_real_llm(self):
        mock_io = MockIO(
            [
                "My budget is around $50",
                "They like building toys and science kits",
                "Safety is important for a 7-year-old",
                "Educational value would be good",
                "Please finalize the criteria now with budget included",
            ]
        )

        criteria = EvaluationCriteria.generate_from_chat(
            context="choosing a birthday gift for a 7-year-old",
            session=Session(io=mock_io, state=SessionLog(), config=_CONFIG),
        )

        self.assertIsInstance(criteria, EvaluationCriteria)
        self.assertGreaterEqual(len(criteria.criteria), 2)

        budget_found = any(c.name.lower() == "budget" for c in criteria.criteria)
        self.assertTrue(
            budget_found,
            f"Criteria missing 'budget'. Found: {[c.name for c in criteria.criteria]}",
        )

    @timeout(eval_timeout(_CONFIG))
    def test_uncooperative_user_max_turns(self):
        mock_io = MockIO(
            [
                "I'd rather not say.",
                "I don't want to answer that.",
                "No, I won't discuss it.",
            ]
        )

        with self.assertRaises((TurnLimitExceededError, WorkflowStepFailedError)):
            EvaluationCriteria.generate_from_chat(
                context="choosing a laptop for programming",
                session=Session(
                    io=mock_io,
                    state=SessionLog(),
                    config=_CONFIG,
                    # The runaway guard is the caller's to set.
                    budget=TurnBudget(3),
                ),
            )

    @timeout(eval_timeout(_CONFIG))
    def test_conversation_action_format(self):
        orchestrator = WorkflowStep(
            config=WorkflowStepConfig(
                prompt=(
                    "You are a helpful assistant for creating evaluation criteria. "
                    "When you use the success tool, you MUST include a criterion "
                    "named 'budget' (lowercase). Use the continue tool to ask "
                    "questions, the success tool to return criteria, and the "
                    "failure tool if unable to help. The success tool carries "
                    "only the result."
                ),
                response_model=EvaluationCriteria,
                max_turns=5,
                model=_CONFIG.model,
                provider=_CONFIG.provider,
                api_base=_CONFIG.api_base,
                api_key_env=_CONFIG.api_key_env,
                transport_retries=_CONFIG.max_retries,
                attempt_timeout_seconds=_CONFIG.attempt_timeout_seconds,
                request_timeout_seconds=_CONFIG.request_timeout_seconds,
                first_event_timeout_seconds=_CONFIG.first_event_timeout_seconds,
                initial_messages=[
                    {
                        "role": "user",
                        "content": "I want to create criteria for choosing a laptop. My budget is $1000.",
                    }
                ],
                on_continue=_continuing,
                on_success=_success,
                on_failure=_failure,
            )
        )

        result = orchestrator.process_turn("Please include budget as a criterion")
        for _ in range(3):
            if result.is_complete:
                break
            result = orchestrator.process_turn("Please go ahead and create the criteria with budget.")
        self.assertIsInstance(result, TurnResult)
        self.assertTrue(result.is_complete)
        self.assertIsNone(result.message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
