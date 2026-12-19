"""One invocation of a workflow step: the function, its arguments and the run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["StepCall", "qualified_name"]


def qualified_name(func: Callable[..., Any]) -> str:
    """The step's fully qualified name: its module and its qualified name."""
    return f"{func.__module__}.{func.__qualname__}"


@dataclass
class StepCall:
    """One invocation of a workflow step: the function, its arguments and the run.

    The call is everything the caller supplied. The decorator's own options
    (chat, rules, config) live on the definition, not here.
    """

    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    session: Any
    debug: Any = None
    tools: Any = ()
    deps: Any = None
    output_path: Any = None
