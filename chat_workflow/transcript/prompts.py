"""The prompts the framework injects, and the entry kinds a person saw."""

from __future__ import annotations

__all__ = ["CORRECTION_PROMPTS", "FRAMEWORK_PROMPTS", "INTERNAL_PROMPTS", "USER_KINDS"]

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


# The prompts the framework injects after a turn it corrects: a failure that
# gets one more turn. The corrected turn was never delivered to the user, so
# the user view drops it.
CORRECTION_PROMPTS = frozenset(
    {
        "You returned failure. Continue with what you were given: propose the "
        "result, or ask the one question you still need. Failure is only for a "
        "user who refuses to engage or input that cannot be interpreted.",
    }
)


INTERNAL_PROMPTS = FRAMEWORK_PROMPTS | CORRECTION_PROMPTS
