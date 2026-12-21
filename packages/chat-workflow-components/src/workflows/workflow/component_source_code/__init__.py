"""The generated component's source code and the rules it is held to.

This package keeps the import path of the module it replaced: the artifact
class, its rules, and the helpers the tests call directly.
"""

# lucidlint: ignore-file private-code-leakage the facade re-exports this package's own helpers for the old import path

from __future__ import annotations

from .componentsourcecode import ComponentSourceCode
from .componentsourcecode import _repository_root as _repository_root
from .componentsourcecode import _ruff_format as _ruff_format
from .componentsourcecode import _ruff_import_sort as _ruff_import_sort
from .componentsourcecode import _ruff_violations as _ruff_violations
from .componentsourcecode import _validation_rules_error as _validation_rules_error

__all__ = [
    "ComponentSourceCode",
]
