"""A validation rule for the generated Pydantic model."""

from __future__ import annotations

import re
from typing import override

from pydantic import Field, field_validator

from chat_workflow.rendering import Renderable, RenderContext

__all__ = ["ValidationRule"]

_TYPE_IN_RULE = re.compile(
    r"\b(str|int|float|bool|dict|datetime)\b"
    r"|\b(list|set|tuple|dict|Optional)\["
    r"|\|\s*None\b"
)


class ValidationRule(Renderable):
    """A validation rule for the generated Pydantic model.

    Captures a business rule or quality criterion that should be enforced
    as a @model_validator or @field_validator in the generated code.
    """

    rule: str = Field(
        ...,
        description=("Validation rule text (e.g. 'description must not exceed 3 sentences')"),
        min_length=1,
    )
    domain_origin: str = Field(
        ...,
        description=("The 'what good looks like' statement or business rule this validation came from"),
        min_length=1,
    )

    @field_validator("rule")
    @classmethod
    def _the_rule_is_prose(cls, value: str) -> str:
        """A rule is the user's words; a type expression is not a rule."""
        if _TYPE_IN_RULE.search(value):
            raise ValueError(
                "A rule is prose in the user's words, not a type expression: "
                "say 'a description', 'a list of names', 'an optional date', "
                "never 'str', 'list[...]', or '| None'."
            )
        return value

    @override
    def render(self, context: RenderContext) -> str:
        """Say the rule in the user's words."""
        return self.rule
