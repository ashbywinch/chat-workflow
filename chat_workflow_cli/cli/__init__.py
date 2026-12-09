"""The CLI package: automatic workflow discovery behind ``chat_workflow_cli.cli:app``."""

from .buildcliapp import build_cli_app
from .buildworkflowsubapp import build_workflow_sub_app as _build_workflow_sub_app
from .cliapp import CliApp
from .discoverclassworkflowmethods import discover_class_workflow_methods as _discover_class_workflow_methods
from .discoverworkflowfunctions import discover_workflow_functions
from .discoverworkflows import discover_workflows
from .snaketokebab import snake_to_kebab as _snake_to_kebab
from .workflowclass import WorkflowClass
from .workflowcommand import WorkflowCommand
from .workflowmodule import WorkflowModule

app = build_cli_app()

__all__ = [
    "CliApp",
    "WorkflowClass",
    "WorkflowCommand",
    "WorkflowModule",
    "_build_workflow_sub_app",
    "_discover_class_workflow_methods",
    "_snake_to_kebab",
    "app",
    "build_cli_app",
    "discover_workflow_functions",
    "discover_workflows",
]
