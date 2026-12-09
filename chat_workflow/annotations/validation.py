"""Validation: a natural-language validation rule for a field."""

from __future__ import annotations


class Validation:
    """Annotation: a natural-language validation rule for this field.

    Usage::

        class MyModel(BaseModel):
            participants: Annotated[str, Validation("Must have at least 3")]

    Rules are collected by :class:`LLMValidated` and verified via LLM call
    during model validation.
    """

    def __init__(self, rule: str):
        self.rule: str = rule
