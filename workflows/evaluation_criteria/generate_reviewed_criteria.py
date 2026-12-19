"""EvaluationCriteria workflow functions using the chat-workflow framework."""

from __future__ import annotations

from chat_workflow import Session, composite_workflow_step

from .evaluation_criteria import EvaluationCriteria
from .formatter import echo_criteria
from .refine import refine


@composite_workflow_step
def generate_reviewed_criteria(
    context: str = "",
    max_refinements: int = 3,
    *,
    session: Session,
) -> EvaluationCriteria:
    criteria = EvaluationCriteria.generate_from_chat(context=context, session=session)

    for _ in range(max_refinements):
        echo_criteria(
            criteria,
            title="Current criteria:",
            echo=session.say,
        )

        refined = refine(
            initial_object=criteria,
            session=session,
        )

        if refined.model_dump() == criteria.model_dump():
            return refined

        criteria = refined

    return criteria
