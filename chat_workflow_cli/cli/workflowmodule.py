"""WorkflowModule: one workflow package the CLI can expose."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

__all__ = ["WorkflowModule"]


@dataclass(frozen=True)
class WorkflowModule:
    """One workflow package the CLI can expose."""

    # The repo's workflow packages: the CLI's discovery root.
    WORKFLOWS_DIR: ClassVar[Path] = Path(__file__).parent.parent.parent / "workflows"

    name: str
    path: Path

    @classmethod
    def discover(cls) -> list[WorkflowModule]:
        """Every package under ``workflows/`` that carries an ``__init__.py``."""
        if not cls.WORKFLOWS_DIR.exists():
            return []
        return [
            cls(item.name, item)
            for item in cls.WORKFLOWS_DIR.iterdir()
            if item.is_dir() and (item / "__init__.py").exists()
        ]
