"""Type information resolved once from a function's signature."""

from __future__ import annotations

import typing
from collections.abc import Callable
from typing import Any

__all__ = ["Signature"]


class Signature:
    """The resolved type hints for one function's parameters."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func: Callable[..., Any] = func
        self.hints: dict[str, Any] = {}
        try:
            self.hints = typing.get_type_hints(func, include_extras=True)
        except Exception:  # lucidlint: ignore swallow a hint that cannot resolve is absent at discovery
            self.hints = {}

    def hint(self, name: str) -> Any:
        """The parameter's type hint, with ``Annotated`` metadata preserved."""
        return self.hints.get(name)

    def description(self, name: str) -> str | None:
        """The description string in ``Annotated[T, "description"]``, if any."""
        hint = self.hint(name)
        if hint is None:
            return None
        if typing.get_origin(hint) is not typing.Annotated:
            return None
        return next((arg for arg in typing.get_args(hint)[1:] if isinstance(arg, str)), None)

    @staticmethod
    def unwrap(hint: Any) -> Any:
        """Strip an ``Annotated`` wrapper to the bare type."""
        if typing.get_origin(hint) is typing.Annotated:
            return typing.get_args(hint)[0]
        return hint
