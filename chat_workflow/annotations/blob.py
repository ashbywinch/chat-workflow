"""Blob: materialize a field's content to a file on disk."""

from __future__ import annotations


class Blob:
    """Annotation: field content should be materialized to a file on disk.

    Usage::

        class MyModel(BaseModel):
            diagram: Annotated[str, Blob(".mmd")]

    The ``extension`` controls the file suffix used when :class:`BlobSyncMixin`
    writes the field value to disk.
    """

    def __init__(self, extension: str = ".txt"):
        self.extension: str = extension
