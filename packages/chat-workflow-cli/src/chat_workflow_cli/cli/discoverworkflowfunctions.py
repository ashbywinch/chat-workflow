"""discover_workflow_functions: the public workflow functions a module defines."""

from typing import Any

from .workflowcommand import WorkflowCommand

__all__ = ["discover_workflow_functions"]


def discover_workflow_functions(module: Any) -> list[WorkflowCommand]:
    """The public workflow functions a workflow module defines."""
    return WorkflowCommand.discover(module)
