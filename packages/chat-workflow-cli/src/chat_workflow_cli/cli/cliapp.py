"""CliApp: the CLI's Typer root, with one sub-app per discoverable workflow."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, ClassVar

import typer

from .snaketokebab import snake_to_kebab
from .workflowclass import WorkflowClass
from .workflowcommand import WorkflowCommand
from .workflowmodule import WorkflowModule

__all__ = ["CliApp"]


class CliApp:
    """The CLI's Typer root, with one sub-app per discoverable workflow."""

    HELP: ClassVar[str] = "Chat Workflow CLI - Generate structured data through LLM conversations"

    def __init__(self, importer: Callable[[str], Any] = importlib.import_module):
        self.app: typer.Typer = typer.Typer(help=self.HELP)
        self._importer: Callable[[str], Any] = importer

    def attach_workflows(self) -> typer.Typer:
        """Attach every workflow that imports, then return the root app."""
        for workflow in WorkflowModule.discover():
            sub_app = self.workflow_sub_app(workflow.name)
            if sub_app is None:
                continue
            self.app.add_typer(sub_app, name=snake_to_kebab(workflow.name))
        return self.app

    def workflow_sub_app(self, workflow_name: str) -> typer.Typer | None:
        """One workflow module's commands as a Typer sub-app, or None when it has none."""
        module_name = f"workflows.{workflow_name}"
        try:
            module = self._importer(module_name)
        except ImportError:
            # An unimportable workflow is skipped; the CLI still lists the rest.
            return None

        functions = WorkflowCommand.discover(module)
        class_groups = WorkflowClass.discover(module)
        if not functions and not class_groups:
            return None

        sub_app = typer.Typer(help=f"Commands for {workflow_name} workflow")

        # Register module-level functions as flat commands.
        for command in functions:
            command.register(sub_app)

        # A module with one workflow class and no module-level functions is the
        # workflow itself: its methods are the commands (e.g. `workflow create`).
        # A class group would only repeat the module name.
        if len(class_groups) == 1 and not functions:
            for command in class_groups[0].commands:
                command.register(sub_app)
            return sub_app

        # Register class-level methods as class sub-apps. The class may declare a
        # user-facing CLI name (e.g. WorkflowSpec -> "workflow") because the spec
        # suffix is an internal term; the command names what it creates.
        for group in class_groups:
            cli_name = getattr(getattr(module, group.name), "__cli_name__", group.name)
            class_app = typer.Typer(help=f"Commands for {cli_name}")
            for command in group.commands:
                command.register(class_app)
            sub_app.add_typer(class_app, name=snake_to_kebab(cli_name))

        return sub_app
