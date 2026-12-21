"""build_workflow_sub_app: one workflow module's commands as a Typer sub-app."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import typer

from .cliapp import CliApp

__all__ = ["build_workflow_sub_app"]


def build_workflow_sub_app(
    workflow_name: str,
    importer: Callable[[str], Any] = importlib.import_module,
) -> typer.Typer | None:
    """Build one workflow's sub-app, importing through ``importer``."""
    return CliApp(importer=importer).workflow_sub_app(workflow_name)
