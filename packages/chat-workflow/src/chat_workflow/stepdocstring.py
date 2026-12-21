"""Render a step's docstring with its call-time values interpolated."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any

__all__ = ["StepDocstring"]


class StepDocstring:
    """The step's own procedure, with the call-time values interpolated."""

    def __init__(
        self,
        func: Callable[..., Any],
        # lucidlint: ignore record-shape the call-time kwargs are arbitrary per workflow function
        runtime_kwargs: dict[str, Any],
    ) -> None:
        self.func: Callable[..., Any] = func
        self.runtime_kwargs: dict[str, Any] = runtime_kwargs

    def render(self) -> str:
        """The docstring, with method-call placeholders evaluated first.

        Python's ``str.format`` cannot call methods, so a placeholder such as
        ``{initial_object.model_dump()}`` is evaluated before formatting. A
        missing key leaves the placeholder in place.
        """
        docstring = self.func.__doc__
        if not docstring:
            return ""
        docstring = inspect.cleandoc(docstring)
        method_pattern = re.compile(r"\{(\w+)\.(\w+)\(\)\}")

        def replace_method_call(match: re.Match[str]) -> str:
            var_name, method_name = match.group(1), match.group(2)
            if var_name not in self.runtime_kwargs:
                return match.group(0)
            method = getattr(self.runtime_kwargs[var_name], method_name, None)
            if method is None or not callable(method):
                return match.group(0)
            result = method()
            return result if isinstance(result, str) else str(result)

        processed = method_pattern.sub(replace_method_call, docstring)
        try:
            return processed.format(**self.runtime_kwargs)
        except KeyError:
            return processed
