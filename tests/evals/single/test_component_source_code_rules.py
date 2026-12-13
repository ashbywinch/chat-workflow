"""Eval tests for ComponentSourceCode LLM-judged validation rules.

Tests that High Cohesion and Complete Functionality are enforced by the judge
during model construction.

These tests call real LLM APIs and require config.json + API key.
"""

# lucidlint: ignore-file fakefs the generated module is written to a temp file for validation

import tempfile
import unittest
from pathlib import Path
from typing import override

from pydantic import ValidationError as PydanticValidationError

from chat_workflow import Config
from tests.conftest import timeout
from tests.evals.helpers import make_config
from tests.sample_code import (
    LOW_COHESION_CODE,
    VALID_COMPONENT_CODE,
)
from workflows.workflow.component_source_code import ComponentSourceCode


class TestComponentSourceCodeLlmValidationEval(unittest.TestCase):
    """Eval tests for LLM-judged _validation_rules on ComponentSourceCode.

    These tests call real LLM APIs and verify that the validation rules
    catch structural and quality issues in generated component code.
    """

    @override
    def setUp(self):
        self.config = make_config()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _source(self, code: str) -> ComponentSourceCode:
        with Config.use(self.config):
            return ComponentSourceCode.write(code, path=Path(self._tmp.name) / "component.py")

    @timeout(600)
    def test_valid_code_passes_llm_validation(self):
        """Code that satisfies all rules should pass LLM validation."""
        component = self._source(VALID_COMPONENT_CODE)
        self.assertIsInstance(component, ComponentSourceCode)
        self.assertIn("class MinutesDraft", component.code)

    @timeout(600)
    def test_low_cohesion_code_fails_llm_validation(self):
        """Code mixing the artifact with cross-cutting concerns fails High Cohesion."""
        from chat_workflow.exceptions import ValidationError

        with self.assertRaises((ValidationError, PydanticValidationError)) as ctx:
            self._source(LOW_COHESION_CODE)

        self.assertIn("cross-cutting", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
