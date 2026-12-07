"""The workflow spec, its interface, and the design they are built from.

This package keeps the import path of the module it replaced: the spec, its
interface, the design value, and the helpers the tests call directly.
"""

# lucidlint: ignore-file private-code-leakage the facade re-exports this package's own helpers for the old import path

from __future__ import annotations

from .primaryoutput import PrimaryOutput
from .workflowdesign import WorkflowDesign
from .workflowdesign import _input_matches as _input_matches
from .workflowdesign import _primary_output as _primary_output
from .workflowdesign import _same_step as _same_step
from .workflowdesign import _workflow_name as _workflow_name
from .workflowinterface import WorkflowInterface
from .workflowspec import WorkflowSpec

__all__ = [
    "PrimaryOutput",
    "WorkflowDesign",
    "WorkflowInterface",
    "WorkflowSpec",
]
