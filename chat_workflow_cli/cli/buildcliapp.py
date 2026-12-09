"""build_cli_app: the root Typer app with every discoverable workflow attached."""

import typer

from .cliapp import CliApp

__all__ = ["build_cli_app"]


def build_cli_app() -> typer.Typer:
    """The CLI app, with one sub-app per discoverable workflow."""
    return CliApp().attach_workflows()
