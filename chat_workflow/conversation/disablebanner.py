"""Disable PydanticAI's first-run banner: the library starts the runs."""

from __future__ import annotations

import pydantic_ai

__all__ = ["disable_banner"]


# The library starts the runs, so the library owns the output: PydanticAI's
# first-run banner is for a person wiring an agent by hand, not for a workflow
# CLI or a server's logs. (The documented switch, set once before any run;
# `setattr` because the flag reads as a module constant to a checker.)
def disable_banner() -> None:
    enabled = False
    setattr(pydantic_ai, "BANNER_ENABLED", enabled)  # noqa: B010 — a module constant to the checker


disable_banner()
