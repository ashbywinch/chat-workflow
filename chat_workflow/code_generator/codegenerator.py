"""Generate Python source for a model class, its workflow method and validator."""

from __future__ import annotations

from collections.abc import Sequence

import libcst as cst

from .fieldspec import FieldSpec

__all__ = ["CodeGenerator"]


class CodeGenerator:
    """Generate one model class from its name and fields.

    The class name and fields are the state: every method answers a question
    about the same class, so the caller states them once.
    """

    def __init__(self, class_name: str = "", fields: Sequence[FieldSpec] = ()) -> None:
        self.class_name: str = class_name
        self.fields: tuple[FieldSpec, ...] = tuple(fields)

    @staticmethod
    def formatted_source(source: str) -> str:
        """Return ``source`` with libcst's canonical spacing."""
        return cst.parse_module(source).code

    def code(self) -> str:
        """This class as a bare class definition, rendered by libcst."""
        statements: list[cst.BaseSmallStatement] = [
            cst.AnnAssign(
                target=cst.Name(field.name),
                annotation=cst.Annotation(cst.Name(field.field_type)),
            )
            for field in self.fields
        ]
        body = cst.IndentedBlock(
            body=[cst.SimpleStatementLine(body=[statement]) for statement in statements],
        )
        class_def = cst.ClassDef(name=cst.Name(self.class_name), body=body)
        return cst.Module([class_def]).code

    def workflow_method(self) -> str:
        """An ``@atomic_workflow_step`` / ``@classmethod`` method for this class."""
        return (
            "@atomic_workflow_step\n"
            "@classmethod\n"
            "def generate_from_chat(\n"
            "    cls,\n"
            "    context: str,\n"
            "    session = None,\n"
            "):\n"
            f'    """Workflow method for {self.class_name}."""\n'
            "    ...\n"
        )

    @staticmethod
    def model_validator(rule: str, field_name: str | None = None) -> str:
        """A ``@model_validator`` method enforcing ``rule``.

        The first word of ``rule`` is the field name unless ``field_name``
        names it explicitly.
        """
        if field_name is None:
            field_name = rule.split()[0]
        return (
            "from chat_workflow import ValidationError\n"
            "\n"
            '@model_validator(mode="after")\n'
            "def validate_business_rules(self):\n"
            f"    if not self.{field_name}:\n"
            f'        raise ValidationError("{rule}")\n'
            "    return self\n"
        )

    def class_definition(self, validation_rules: str | None = None) -> str:
        """A complete ``InteractiveEntity`` subclass for this class and fields."""
        lines: list[str] = [
            "from __future__ import annotations",
            "",
            f"from pydantic import {', '.join(self._pydantic_names())}",
            "",
            f"from chat_workflow import {', '.join(self._chat_names(validation_rules))}",
            "",
            f"class {self.class_name}(InteractiveEntity):",
        ]
        if validation_rules:
            lines.append(f'    _validation_rules: str = "{validation_rules}"')
            lines.append("")
        lines.extend(self._field_lines())

        self._method_header(
            lines,
            ['    @model_validator(mode="after")'],
            "    def validate_business_rules(self):",
        )
        if validation_rules:
            lines.extend(self._empty_guard(validation_rules.split()[0], validation_rules))
        elif self.fields:
            first_field = self.fields[0].name
            lines.extend(self._empty_guard(first_field, f"{first_field} must be non-empty"))
        else:
            lines.append("        pass")
        lines.append("        return self")

        self._method_header(
            lines,
            ["    @atomic_workflow_step", "    @classmethod"],
            "    def generate_from_chat(",
        )
        lines.append("        cls,")
        lines.append("        context: str,")
        lines.append("        session = None,")
        lines.append("    ):")
        lines.append(f'        """{self.class_name} workflow."""')
        lines.append("        ...")
        lines.append("")

        return "\n".join(lines)

    def _pydantic_names(self) -> list[str]:
        """The names this class imports from pydantic."""
        names = ["model_validator"]
        if self.fields:
            names.insert(0, "Field")
        return names

    def _chat_names(self, validation_rules: str | None) -> list[str]:
        """The names this class imports from chat_workflow."""
        names = ["InteractiveEntity", "atomic_workflow_step"]
        if validation_rules or self.fields:
            names.insert(1, "ValidationError")
        return names

    def _field_lines(self) -> list[str]:
        """One indented, complete field declaration per field."""
        return [f"    {field.source()}" for field in self.fields]

    @staticmethod
    def _empty_guard(field: str, message: str) -> list[str]:
        """An indented guard that rejects an empty ``field``."""
        return [
            f"        if not self.{field}:",
            f'            raise ValidationError("{message}")',
        ]

    @staticmethod
    def _method_header(lines: list[str], decorators: list[str], signature: str) -> None:
        """Append a blank line, the decorators and the method signature."""
        lines.append("")
        lines.extend(decorators)
        lines.append(signature)
