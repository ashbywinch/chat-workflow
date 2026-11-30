"""Eval tests that exercise real LLM validation on the framework's own
classes via the Pydantic validator chain.

Individual rule-vs-violation tests use ``llm_judge()``; the integration
tests at the bottom read each framework class's own source file and
validate it through ``ComponentSourceCode`` — proving the framework's
classes satisfy the rules they impose on generated code.
"""

# lucidlint: ignore-file fakefs the subject is a checked-in framework source file the repo ships

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.conftest import timeout
from tests.evals.helpers import (
    JudgeResult,
    llm_judge,
    make_config,
)
from workflows.workflow.component import Component
from workflows.workflow.component_source_code import ComponentSourceCode

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


class TestComponentValidationRulesEval(unittest.TestCase):
    """LLM-judge evals for each Component._validation_rule."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _transcript(self, name: str, purpose: str, expert_role: str) -> str:
        """Format Component fields as a transcript for llm_judge."""
        return (
            "=== Step: identify_from_chat ===\n"
            "Input:\n"
            "  the process description and deliverables\n"
            "Conversation:\n"
            "  (none)\n"
            "Output:\n"
            f"  Component Name: {name}\n"
            f"  Purpose: {purpose}\n"
            f"  Expert Role: {expert_role}\n"
            "  Owner Role: You\n"
            "  Document: a report\n"
            "  Required Inputs: raw notes\n"
            "  Scope: the artifact described by the purpose."
        )

    def _assert_failed(self, result: JudgeResult) -> None:
        """The judge returned one verdict for the one rule, and it failed."""
        self.assertEqual(len(result.verdicts), 1)
        verdict = result.verdicts[0]
        self.assertFalse(
            verdict.passed,
            f"Rule '{verdict.rule}' should have failed: {verdict.explanation}",
        )

    def _source(self, cls, code: str) -> ComponentSourceCode:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return cls.write(code, path=Path(tmp.name) / "generated.py")

    # ==================================================================
    # Rule 1: Purpose describes domain concept (not just storage)
    #   _validation_rules[0]
    # ==================================================================

    _RULE_PURPOSE_DOMAIN: dict[str, str] = {
        "Purpose describes domain concept": Component._validation_rules[0],
    }

    @timeout(600)
    def test_purpose_describes_domain_concept_violation(self):
        """Purpose that merely describes data storage should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="InvoiceStore",
            purpose=(
                "Stores invoice data in a database table with fields for amount, "
                "date, and status; it exists only to store rows and does not "
                "create, interpret, or improve an invoice"
            ),
            expert_role="Invoice Processing Clerk",
        )
        result: JudgeResult = llm_judge(self._RULE_PURPOSE_DOMAIN, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 2: Name is a noun
    #   _validation_rules[1]
    # ==================================================================

    _RULE_NAME_NOUN: dict[str, str] = {
        "Name is a noun": Component._validation_rules[1],
    }

    @timeout(600)
    def test_name_is_noun_violation(self):
        """Name that is a verb phrase should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="GenerateInvoice",
            purpose="Creates invoices from start to finish",
            expert_role="Invoice Processing Clerk",
        )
        result: JudgeResult = llm_judge(self._RULE_NAME_NOUN, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 3: Expert role is specific (not generic)
    #   _validation_rules[2]
    # ==================================================================

    _RULE_EXPERT_SPECIFIC: dict[str, str] = {
        "Expert role is specific": Component._validation_rules[2],
    }

    @timeout(600)
    def test_expert_role_specific_violation(self):
        """Vague/generic expert role should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="Invoice",
            purpose="Creates invoices from start to finish",
            expert_role="Expert",
        )
        result: JudgeResult = llm_judge(self._RULE_EXPERT_SPECIFIC, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 4: Single Artifact Type Rule
    #   _validation_rules[3]
    # ==================================================================

    _RULE_SINGLE_ARTIFACT: dict[str, str] = {
        "Single Artifact Type Rule": Component._validation_rules[4],
    }

    @timeout(600)
    def test_single_artifact_type_violation(self):
        """Purpose describing two artifact types should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="InvoiceManager",
            purpose="Invoice processing pipeline with integrated timesheet management",
            expert_role="Invoice Processing Specialist",
        )
        result: JudgeResult = llm_judge(self._RULE_SINGLE_ARTIFACT, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 5: Single Responsibility
    #   _validation_rules[4]
    # ==================================================================

    _RULE_SINGLE_RESP: dict[str, str] = {
        "Single Responsibility": Component._validation_rules[5],
    }

    @timeout(600)
    def test_single_responsibility_violation(self):
        """Purpose describing multiple responsibilities should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="InvoiceManager",
            purpose="Oversees customer onboarding handles billing inquiries manages support tickets",
            expert_role="Invoice Processing Specialist",
        )
        result: JudgeResult = llm_judge(self._RULE_SINGLE_RESP, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 6: No Multiple Artifact Creation
    #   _validation_rules[5]
    # ==================================================================

    _RULE_NO_MULTI_CREATE: dict[str, str] = {
        "No Multiple Artifact Creation": Component._validation_rules[6],
    }

    @timeout(600)
    def test_no_multiple_artifact_creation_violation(self):
        """Purpose implying creation of multiple distinct artifacts should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="DataManager",
            purpose="Creates customer invoices generates monthly reports produces analytics dashboards",
            expert_role="Data Management Specialist",
        )
        result: JudgeResult = llm_judge(self._RULE_NO_MULTI_CREATE, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 7: Clear Boundaries
    #   _validation_rules[6]
    # ==================================================================

    _RULE_CLEAR_BOUNDARIES: dict[str, str] = {
        "Clear Boundaries": Component._validation_rules[7],
    }

    @timeout(600)
    def test_clear_boundaries_violation(self):
        """Vague purpose without clear boundaries should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="SystemManager",
            purpose="Handles everything related to the business operations of the company",
            expert_role="System Administrator",
        )
        result: JudgeResult = llm_judge(self._RULE_CLEAR_BOUNDARIES, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 8: Encapsulation
    #   _validation_rules[7]
    # ==================================================================

    _RULE_ENCAPSULATION: dict[str, str] = {
        "Encapsulation": Component._validation_rules[8],
    }

    @timeout(600)
    def test_encapsulation_violation(self):
        """Purpose mixing unrelated domain concerns should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="DataHub",
            purpose="Manages user authentication database backups email notifications",
            expert_role="Data Hub Administrator",
        )
        result: JudgeResult = llm_judge(self._RULE_ENCAPSULATION, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Rule 9: Cohesion
    #   _validation_rules[8]
    # ==================================================================

    _RULE_COHESION: dict[str, str] = {
        "Cohesion": Component._validation_rules[9],
    }

    @timeout(600)
    def test_cohesion_violation(self):
        """Purpose with orphaned functionality should FAIL."""
        config = make_config()
        transcript = self._transcript(
            name="TaskMaster",
            purpose="Handles email notifications performs database maintenance",
            expert_role="Task Master Administrator",
        )
        result: JudgeResult = llm_judge(self._RULE_COHESION, transcript, config)
        self._assert_failed(result)

    # ==================================================================
    # Self-validation: each framework class's source validated as code
    # ==================================================================

    @timeout(600)
    def test_component_source_passes_as_generated_code(self):
        """Component's own source code should satisfy ComponentSourceCode rules."""
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "component.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class Component", gc.code)

    @timeout(600)
    def test_workflow_source_passes_as_generated_code(self):
        """WorkflowSpec own source code should satisfy ComponentSourceCode rules."""
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "workflow_spec.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class WorkflowSpec", gc.code)

    @timeout(600)
    def test_generated_component_source_passes_as_generated_code(self):
        """The generator's own source must satisfy the deterministic rules.

        The judged rule that reserves `_validation_rules` for domain-quality
        criteria applies to a *generated* model. `ComponentSourceCode` is the
        generator, so its rules describe the code it produces; asking the judge
        to apply that rule to the generator itself is a category error.
        """
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "component_source_code.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class ComponentSourceCode", gc.code)

    @timeout(600)
    def test_resource_source_passes_as_generated_code(self):
        """Resource model source should satisfy ComponentSourceCode rules."""
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "models" / "resource.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class Resource", gc.code)

    @timeout(600)
    def test_deliverable_source_passes_as_generated_code(self):
        """Deliverable model source should satisfy ComponentSourceCode rules."""
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "models" / "deliverable.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class Deliverable", gc.code)

    @timeout(600)
    def test_gap_analysis_source_passes_as_generated_code(self):
        """GapAnalysis model source should satisfy ComponentSourceCode rules."""
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "models" / "gap_analysis.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class GapAnalysis", gc.code)

    @timeout(600)
    def test_process_definition_source_passes_as_generated_code(self):
        """ProcessDefinition model source should satisfy the deterministic rules.

        The module now has a `GatheredNotes` helper returned by a module-level
        gathering step. The LLM rule about one artifact per generated component
        is a category error for the framework's own model source; the
        deterministic checks still run.
        """
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "models" / "process_definition.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class ProcessDefinition", gc.code)

    @timeout(600)
    def test_component_spec_source_passes_as_generated_code(self):
        """ComponentSpec source should satisfy ComponentSourceCode rules."""
        class _GC(ComponentSourceCode):
            _skip_llm_validation = False

        code = (_PROJECT_ROOT / "workflows" / "workflow" / "component_spec.py").read_text()
        gc = self._source(_GC, code)
        self.assertIn("class ComponentSpec", gc.code)

if __name__ == "__main__":
    unittest.main(verbosity=2)
