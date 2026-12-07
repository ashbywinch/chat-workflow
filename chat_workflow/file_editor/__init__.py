"""The editor tools a file step binds to its output path.

One tool per action, each with the arguments that action needs. The tools are
bound to the file, so the model cannot pass the wrong path, and a ``replace``
cannot omit the replacement text. A file step adds these after the file is
rejected so the model can inspect and repair it instead of regenerating it.
"""

from __future__ import annotations

from .editortools import EditorTools
from .fileeditortools import FileEditorTools
from .strreplaceeditor import StrReplaceEditor

__all__ = ["EditorTools", "FileEditorTools", "StrReplaceEditor"]
