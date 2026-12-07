"""Just a utility module."""
from __future__ import annotations

from chat_workflow import workflow_step


class Helper:
    """A utility class that is not a component artifact."""

    @workflow_step
    @classmethod
    def some_method(cls) -> str:
        """Do the work."""
        ...
