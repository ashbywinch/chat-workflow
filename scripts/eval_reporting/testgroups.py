"""TestGroups: eval name patterns mapped to report groups."""

from __future__ import annotations

import re


class TestGroups:
    """Name patterns mapped to groups for sensible subtotals."""

    PATTERNS: list[tuple[str, str]] = [
        (r"test_component_validation", "Component Validation"),
        (r"test_conversation_quality", "Conversation Quality"),
        (r"test_conversation_structure", "Conversation Structure"),
        (r"test_debug_streaming", "Debug Streaming"),
        (r"test_domain_exploration", "Domain Exploration"),
        (r"(test_end_to_end|^end_to_end)", "End-to-End Pipeline"),
        (r"test_generated_component_codegen", "Generated Component Codegen"),
        (r"test_generated_component_rules", "Generated Component Rules"),
        (r"test_interaction_gathering|gather_interaction", "Interaction Gathering"),
        (r"test_output_|test_resource_", "Output & Resource"),
        (r"test_process_definition", "Process Definition"),
        (r"test_real_api", "Real API"),
        (r"test_structural_design|design_from_domain", "Structural Design"),
        (r"test_workflow_evals", "Workflow Evals"),
        (r"test_workflow_pipeline", "Workflow Pipeline"),
        (r"multi_turn_component_design", "Generated Component Design"),
        (r"multi_turn_component_identification", "Component Identification"),
    ]

    def __init__(self) -> None:
        self._patterns: list[tuple[re.Pattern[str], str]] = [
            (re.compile(pattern), group) for pattern, group in self.PATTERNS
        ]

    def for_test(self, test_name: str) -> str:
        """Return the group whose pattern first matches *test_name*."""
        for pattern, group in self._patterns:
            if pattern.search(test_name):
                return group
        return "Other"
