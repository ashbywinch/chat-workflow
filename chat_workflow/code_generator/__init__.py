"""Code generation utilities using libcst, verified with ruff.

``generate_code()`` accepts either a string of Python code (pass-through with
formatting) or keyword arguments ``class_name`` and ``fields`` to generate a
class. ``generate_class()`` builds a complete ``InteractiveEntity`` subclass,
and ``verify_code()`` formats generated source and holds it to ``ruff check``.
"""

from .fieldspec import FieldSpec
from .generateclass import generate_class
from .generatecode import generate_code
from .generatefield import generate_field
from .generatemodelvalidator import generate_model_validator
from .generateworkflowmethod import generate_workflow_method
from .importmodule import import_module
from .reloadmodule import reload_module
from .verifycode import verify_code

__all__ = [
    "FieldSpec",
    "generate_class",
    "generate_code",
    "generate_field",
    "generate_model_validator",
    "generate_workflow_method",
    "import_module",
    "reload_module",
    "verify_code",
]
