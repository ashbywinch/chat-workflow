"""WorkflowClass: an exported class whose public methods are workflow commands."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from .workflowcommand import WorkflowCommand

__all__ = ["WorkflowClass"]


@dataclass(frozen=True)
class WorkflowClass:
    """An exported class whose public methods are workflow commands."""

    name: str
    commands: list[WorkflowCommand]

    @classmethod
    def discover(cls, module: Any) -> list[WorkflowClass]:
        """The exported classes of ``module`` whose public methods are workflow steps."""
        exported = set(getattr(module, "__all__", []))
        groups: list[WorkflowClass] = []
        for name, obj in inspect.getmembers(module):
            if not inspect.isclass(obj) or name not in exported:
                continue
            commands = WorkflowCommand.attached_to(obj)
            if commands:
                groups.append(cls(name, commands))
        return groups
