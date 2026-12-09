"""The judge's verdicts are cached against the content they judged.

Nesting a validated model in an assembly re-runs its validators. An unchanged
instance must not be judged twice, and a copy whose field changed must be
judged again — trust belongs to the data, not to the object that carried it.
"""

import os
import unittest
from typing import ClassVar, Self, override
from unittest.mock import patch

from pydantic import BaseModel, model_validator

from chat_workflow.mixins import LLMValidated, RulePassed, RuleVerdicts

_RULE = "The name is not empty"


class _Judged(LLMValidated):
    name: str

    _validation_rules: ClassVar[list[str]] = [_RULE]

    # The judge is injected by overriding the transport: no network, and the
    # cache is exercised exactly as production would exercise it.
    judged: ClassVar[list[str]] = []
    runs: ClassVar[int] = 0

    @classmethod
    @override
    def _judge_rules(cls, data: str, rules: list[str]) -> RuleVerdicts:
        cls.judged.append(data)
        return RuleVerdicts(
            verdicts=[
                RulePassed(
                    rule=_RULE,
                    reasoning="The name has a value.",
                    verdict="pass",
                    evidence="a",
                )
            ]
        )

    @model_validator(mode="after")
    def _count(self) -> Self:
        # A validator on the model itself so the test can see pydantic's
        # revalidation of a nested instance, independently of the judge.
        _Judged.runs += 1
        return self


class _Assembly(BaseModel):
    item: _Judged


class TestValidationCache(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _Judged.runs = 0
        _Judged.judged = []
        # The unit suite turns the real judge off; this test supplies its own.
        env = patch.dict(os.environ, {"CHAT_WORKFLOW_SKIP_LLM_VALIDATION": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_nesting_an_unchanged_instance_does_not_judge_it_again(self):
        item = _Judged(name="a")
        self.assertEqual(len(_Judged.judged), 1)

        _Assembly(item=item)

        self.assertEqual(_Judged.runs, 2, "pydantic re-ran the nested validator")
        self.assertEqual(len(_Judged.judged), 1, "but not the judge")

    def test_a_copy_with_a_changed_field_is_judged_again(self):
        item = _Judged(name="a")
        changed = item.model_copy(update={"name": "b"})

        _Assembly(item=changed)

        self.assertEqual(len(_Judged.judged), 2)

    def test_an_in_place_change_is_judged_again(self):
        item = _Judged(name="a")
        item.name = "b"

        _Assembly(item=item)

        self.assertEqual(len(_Judged.judged), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
