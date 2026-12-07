"""Import a generated module in a fresh interpreter.

The validator runs this as ``python importprobe.py <path>`` so module-level
side effects and hangs cannot take the validator with them. The exit status
and the traceback on stderr are the verdict.
"""

from __future__ import annotations

import importlib.util
import sys


def main(argv: list[str]) -> int:
    """Import the module at ``argv[1]`` and return its exit status."""
    path = argv[1]
    spec = importlib.util.spec_from_file_location("_generated_component", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
