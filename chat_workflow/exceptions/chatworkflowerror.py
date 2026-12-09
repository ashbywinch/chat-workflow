"""ChatWorkflowError."""

from __future__ import annotations

from typing import override


class ChatWorkflowError(Exception):
    """Base exception for all chat-workflow errors."""

    def __init__(self, message: str = ""):
        super().__init__(message)
        self.message: str = message

    @override
    def __str__(self):
        return self.message if self.message else super().__str__()
