"""Confirms: whether a step's result is something the user can be shown and accept."""

from __future__ import annotations

import types
import typing
from typing import Any

__all__ = ["confirms"]


def _element_type(result_type: Any) -> Any:
    """The record behind a result annotation: a model, or a list of one."""
    hint = result_type
    if typing.get_origin(hint) is typing.Annotated:
        hint = typing.get_args(hint)[0]
    origin = typing.get_origin(hint)
    if origin in (list, tuple):
        args = typing.get_args(hint)
        return args[0] if args else None
    if origin is types.UnionType:
        args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        return args[0] if len(args) == 1 else None
    return hint


def confirms(result_type: Any) -> bool:
    """Whether a step's result is something the user can be shown and accept.

    A result that renders itself is the artifact the step exists to produce; a
    result that does not (internal notes) was never the thing the user sees, so
    it is not a confirmation.
    """
    element = _element_type(result_type)
    return isinstance(element, type) and callable(getattr(element, "render", None))
