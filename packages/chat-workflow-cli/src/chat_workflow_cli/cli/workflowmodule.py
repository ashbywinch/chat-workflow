"""WorkflowModule: one workflow package the CLI can expose."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

__all__ = ["WorkflowModule"]


@dataclass(frozen=True)
class WorkflowModule:
    """One workflow package the CLI can expose."""

    name: str
    path: Path

    @staticmethod
    def workflows_dir() -> Path | None:
        """The installed ``workflows`` package root, when the component package exists."""
        spec = importlib.util.find_spec("workflows")
        if spec is None or spec.origin is None:
            return None
        return Path(spec.origin).parent

    @classmethod
    def discover(cls) -> list[WorkflowModule]:
        """Every package under ``workflows/`` that carries an ``__init__.py``."""
        root = cls.workflows_dir()
        if root is None or not root.exists():
            return []
        return [
            cls(item.name, item)
            for item in root.iterdir()
            if item.is_dir() and (item / "__init__.py").exists()
        ]
