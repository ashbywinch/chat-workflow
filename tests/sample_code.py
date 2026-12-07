"""Shared sample modules for testing ComponentSourceCode validation.

These are realistic generated components used by more than one test. Each one
lives in ``tests/fixtures/sample_code/`` so a reader can lint it, run it, and
see exactly what the validator is given.
"""

from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def read_fixture(*parts: str) -> str:
    """Read one fixture file as text.

    A fixture whose content is deliberately not a valid Python module keeps a
    ``.py.txt`` name so the lint gate does not treat it as source.
    """
    return FIXTURES.joinpath(*parts).read_text(encoding="utf-8")


VALID_COMPONENT_CODE = read_fixture("sample_code", "valid_component.py")

INVALID_SYNTAX_CODE = read_fixture("sample_code", "invalid_syntax.py.txt")

NO_BASEMODEL_CODE = read_fixture("sample_code", "no_basemodel.py")

MULTIPLE_BASEMODEL_CODE = read_fixture("sample_code", "multiple_basemodel.py")

NO_WORKFLOW_CODE = read_fixture("sample_code", "no_workflow.py")

LOW_COHESION_CODE = read_fixture("sample_code", "low_cohesion.py")

INCOMPLETE_CODE = read_fixture("sample_code", "incomplete.py")

MULTI_ARTIFACT_CODE = read_fixture("sample_code", "multi_artifact.py")

NESTED_BASEMODEL_CODE = read_fixture("sample_code", "nested_basemodel.py")

SECOND_ARTIFACT_CODE = read_fixture("sample_code", "second_artifact.py")

MULTIPLE_RETURN_TYPES_CODE = read_fixture("sample_code", "multiple_return_types.py")

CREATE_UPDATE_CODE = read_fixture("sample_code", "create_update.py")

AUXILIARY_RETURN_CODE = read_fixture("sample_code", "auxiliary_return.py")

NOOP_VALIDATOR_CODE = read_fixture("sample_code", "noop_validator.py")
