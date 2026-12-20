"""Eval: the conversation criteria are conditions, not instructions.

The rule lives on :class:`ConversationChecklist` as an object validation rule;
this eval constructs the object with the judge enabled.
"""

import unittest

from chat_workflow import Config
from chat_workflow.conversation_rules import DEFAULT_RULES
from chat_workflow.conversationchecklist import ConversationChecklist
from chat_workflow.models import ConversationCriterion
from tests.conftest import timeout
from tests.evals.helpers import make_config
from workflows.workflow import conversation_rules as authored


class _JudgedChecklist(ConversationChecklist):
    """The catalogue with the object judge enabled."""

    _skip_llm_validation = False


AUTHOR_RULES = [
    value for value in vars(authored).values() if isinstance(value, ConversationCriterion)
]


class TestConversationCriteriaEval(unittest.TestCase):
    """The checklist is an object; its rule is an object validation rule."""

    @timeout(600)
    def test_each_criterion_is_a_condition(self):
        with Config.use(make_config()):
            _JudgedChecklist(rules=[*DEFAULT_RULES, *AUTHOR_RULES])


if __name__ == "__main__":
    unittest.main(verbosity=2)
