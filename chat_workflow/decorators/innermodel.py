"""The result model behind a return type, unwrapping ``list[Model]``."""

from __future__ import annotations

from typing import Annotated, Any, get_args, get_origin

__all__ = ["inner_model"]


def inner_model(return_type: Any) -> Any:
    """Return the result model behind a return type, unwrapping ``list[Model]``."""
    origin = get_origin(return_type)
    if origin is Annotated:
        return inner_model(get_args(return_type)[0])
    if origin is list:
        arguments = get_args(return_type)
        if arguments:
            return arguments[0]
    return return_type
