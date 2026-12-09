"""Annotation classes for chat-workflow fields.

Metadata annotations applied to Pydantic model fields with
``typing.Annotated`` to control file materialization (``Blob``) and
natural-language validation rules (``Validation``).
"""

from .blob import Blob
from .projection import Projection
from .userlabel import UserLabel
from .userlabels import UserLabels, user_labels
from .validation import Validation

__all__ = [
    "Blob",
    "Projection",
    "UserLabel",
    "UserLabels",
    "Validation",
    "user_labels",
]
