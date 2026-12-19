"""UserLabel: the phrase to use with the user for a field."""

from __future__ import annotations


class UserLabel:
    """Annotation: the phrase to use with the user instead of this field's name.

    The result schema is internal vocabulary. This label tells the model what
    to say in ``message`` instead, and which internal forms must not leak.
    The user's own word always wins over the phrase.

    Usage::

        class Resource(BaseModel):
            source: Annotated[
                str,
                UserLabel("where it comes from", "source"),
            ]

    A common English word (``name``, ``format``, ``description``) can set
    ``guard=False``: the prompt still suggests the phrase, but the guard does
    not reject the word when it is ordinary language rather than schema
    leakage.
    """

    def __init__(
        self,
        phrase: str,
        aliases: str | tuple[str, ...] = (),
        *,
        guard: bool = True,
    ):
        self.phrase: str = phrase
        self.aliases: tuple[str, ...] = (aliases,) if isinstance(aliases, str) else tuple(aliases)
        self.guard: bool = guard

    def __get_pydantic_json_schema__(self, schema, handler):
        """Give the field the user's label as its schema ``userLabel``.

        The model reads the tool schema, so ``userLabel`` is where the phrase
        lives; the field's property name stays the actual field name, and the
        description stays the field's meaning.
        """
        json_schema = handler(schema)
        resolved = handler.resolve_ref_schema(json_schema)
        resolved["userLabel"] = self.phrase
        return json_schema
