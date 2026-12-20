"""EditorTools: the bound editor tools, one named field per action."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple


class EditorTools(NamedTuple):
    """The bound editor tools, one named field per action."""

    view_file: Callable[..., str]
    create_file: Callable[..., str]
    replace_in_file: Callable[..., str]
    insert_in_file: Callable[..., str]
    undo_edit: Callable[..., str]
