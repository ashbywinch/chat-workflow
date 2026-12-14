"""The @composite_workflow_step decorator: pass through and record the call."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from ..turn_budget import DEFAULT_SESSION_MAX_TURNS, TurnBudget
from .stepcall import qualified_name

__all__ = ["composite_workflow_step"]

# A composite's own inputs are the business parameters it was called with.
# Filesystem targets and the session are plumbing: they shape where the run
# writes, not what the run was asked to make.
_COMPOSITE_PLUMBING = frozenset({"session", "output_dir", "cwd"})


def composite_workflow_step(func: Callable[..., Any]) -> Callable[..., Any]:
    """Passes through to the wrapped function. Caller must provide ``session=``.

    A composite orchestrates child steps and has no conversation of its own, so
    it is never chat-on: there is no ``chat`` option and its call frame is not a
    chat.
    """

    raw_func = func.__func__ if isinstance(func, classmethod) else func

    @wraps(raw_func)
    def wrapper(*args, **kwargs):
        session = kwargs.get("session")
        if session is not None:
            if getattr(session, "budget", None) is None:
                session.budget = TurnBudget(DEFAULT_SESSION_MAX_TURNS)
            # A composite is a call like any other; it just owns its turns in
            # the gaps between the calls it makes. A depth-0 call becomes the
            # session's result; a nested one leaves that to its root.
            index = session.state.open_call(
                step=qualified_name(raw_func),
                inputs={key: value for key, value in kwargs.items() if key not in _COMPOSITE_PLUMBING},
                chat=False,
                composite=True,
            )
            try:
                result = raw_func(*args, **kwargs)
            except BaseException:
                session.state.close_call(index, output=None)
                raise
            session.state.close_call(index, output=result)
            return result

        raise TypeError(f"Composite workflow '{raw_func.__name__}' requires 'session' parameter")

    attached = True
    for marker in ("_is_workflow", "_is_workflow_step"):
        setattr(wrapper, marker, attached)
    wrapper._chat = False  # type: ignore[attr-defined]  # the step decorator attaches this metadata

    if isinstance(func, classmethod):
        return classmethod(wrapper)
    return wrapper
