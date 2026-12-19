#!/usr/bin/env python3
"""A projection is derived from the record; the rule judge does not read it.

The diagram is the motivating case: it is rendered deterministically from the
design, so judging its text would judge the same facts twice. The annotation
says that once, on the field, instead of every model overriding the payload.
"""

import unittest
from typing import Annotated, ClassVar

from pydantic import Field

from chat_workflow.annotations import Projection
from chat_workflow.mixins import LLMValidated


class Record(LLMValidated):
    _skip_llm_validation: ClassVar[bool] = True

    text: str = Field(..., description="The source text")
    view: Annotated[str, Projection()] = Field(..., description="A derived view")


class TestProjection(unittest.TestCase):
    def test_the_judge_reads_the_record_but_not_the_projection(self):
        record = Record(text="the source", view="rendered")

        payload = record._judge_payload()

        self.assertIn("the source", payload)
        self.assertNotIn("rendered", payload)
        self.assertEqual(record.model_dump()["view"], "rendered")


if __name__ == "__main__":
    unittest.main(verbosity=2)
