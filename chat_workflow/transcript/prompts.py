"""The prompts the framework injects, and the entry kinds a person saw."""

from __future__ import annotations

__all__ = ["FRAMEWORK_PROMPTS", "USER_KINDS"]

# Entry kinds. ``output`` is the final structured response (the request's
# schema made it, the caller validated it); ``structured-result`` is the typed
# value the workflow produced; ``proposal`` is the framework showing that result
# to the user for confirmation.
USER_KINDS = frozenset({"user", "assistant", "proposal"})

# The framework speaks first and last for a step that has no user of its own.
# These prompts reach the model as user turns, but a person never said them, so
# the user view does not show them and a judge is not asked to read them.
FRAMEWORK_PROMPTS = frozenset(
    {
        "Start the conversation.",
    }
)

