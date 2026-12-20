"""WorkflowCommand: one runnable workflow function or method."""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import typer

from chat_workflow.turn_budget import DEFAULT_SESSION_MAX_TURNS

from ..workflowconsole import WorkflowConsole
from .snaketokebab import snake_to_kebab

__all__ = ["WorkflowCommand"]


@dataclass(frozen=True)
class WorkflowCommand:
    """One runnable workflow function or method."""

    # Parameters injected by the framework, not exposed as CLI options
    INTERNAL_PARAMS: ClassVar[frozenset[str]] = frozenset({"session", "debug"})

    name: str
    func: Callable[..., Any]

    @classmethod
    def discover(cls, module: Any) -> list[WorkflowCommand]:
        """The public workflow functions a workflow module defines."""
        return [
            cls(name, obj)
            for name, obj in inspect.getmembers(module)
            if inspect.isfunction(obj) and not name.startswith("_") and cls._carries_step_marker(obj)
        ]

    @classmethod
    def attached_to(cls, owner: Any) -> list[WorkflowCommand]:
        """The public workflow steps an exported class carries as methods."""
        return [
            cls(name, obj)
            for name, obj in inspect.getmembers(owner)
            if not name.startswith("_") and cls._carries_step_marker(obj)
        ]

    def register(self, app: typer.Typer) -> None:
        """Register this command on ``app``, its parameters as options."""
        try:
            type_hints = typing.get_type_hints(self.func, include_extras=True)
        # lucidlint: ignore swallow an unresolvable annotation is absent; it shows as text
        except (NameError, TypeError):
            # A step's annotation can name a type that only exists at generation
            # time; the CLI then exposes that parameter as plain text.
            type_hints = {}

        sig_params = [
            inspect.Parameter(
                param.name,
                inspect.Parameter.KEYWORD_ONLY,
                default=None if param.default is inspect.Parameter.empty else param.default,
                annotation=type_hints.get(param.name, str),
            )
            for param in inspect.signature(self.func).parameters.values()
            if param.name not in self.INTERNAL_PARAMS
        ]

        # The runaway guard belongs to the session, so every command exposes it
        # as a session option rather than as a workflow parameter.
        sig_params.append(
            inspect.Parameter(
                "max_turns",
                inspect.Parameter.KEYWORD_ONLY,
                default=DEFAULT_SESSION_MAX_TURNS,
                annotation=int,
            )
        )

        def run_cmd(*args, _func=self.func, **workflow_params):
            runner = WorkflowConsole()
            runner.run(_func, workflow_params)

        # Typer reads the signature to build the command's options.
        setattr(  # noqa: B010 — pyrefly has no declared __signature__ attribute on a function
            run_cmd,
            "__signature__",
            inspect.Signature(
                parameters=sig_params,
                return_annotation=inspect.Parameter.empty,
            ),
        )

        app.command(name=snake_to_kebab(self.name))(run_cmd)

    @staticmethod
    def _carries_step_marker(candidate: Any) -> bool:
        return bool(getattr(candidate, "_is_workflow", False) or getattr(candidate, "_is_workflow_step", False))
