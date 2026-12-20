"""discover_workflows: every workflow package the CLI can expose."""

from .workflowmodule import WorkflowModule

__all__ = ["discover_workflows"]


def discover_workflows() -> list[WorkflowModule]:
    """Every package under ``workflows/`` that carries an ``__init__.py``."""
    return WorkflowModule.discover()
