"""Projection: a field derived from the record, not judged by rules."""

from __future__ import annotations


class Projection:
    """Annotation: a field derived from the record; rules do not judge it.

    A projection is computed from the record — a rendered diagram, a summary —
    and is not content the rule judge reads. It stays in the model and in its
    result; only the judge payload omits it.

    Usage::

        class WorkflowSpec(BaseModel):
            diagram: Annotated[str, Blob(".mmd"), Projection()]
    """
