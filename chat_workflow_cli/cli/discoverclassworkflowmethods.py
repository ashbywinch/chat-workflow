"""discover_class_workflow_methods: exported classes whose methods are workflow steps."""

from typing import Any

from .workflowclass import WorkflowClass

__all__ = ["discover_class_workflow_methods"]


def discover_class_workflow_methods(module: Any) -> list[WorkflowClass]:
    """The exported classes of ``module`` whose public methods are workflow steps."""
    return WorkflowClass.discover(module)
