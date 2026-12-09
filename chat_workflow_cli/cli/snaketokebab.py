"""snake_to_kebab: a workflow name as the CLI command name that spells it."""

__all__ = ["snake_to_kebab"]


def snake_to_kebab(name: str) -> str:
    """The kebab-case form of a snake_case name."""
    return name.replace("_", "-")
