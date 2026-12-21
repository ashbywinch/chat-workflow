"""The source-code artifact of one generated component.

`ComponentSourceCode` is the file a generated component is written to. Its
validation rules and the repair helpers beside it are what hold that generated
module to the repository's own standard.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, ClassVar, override

from pydantic import BaseModel

from chat_workflow import atomic_workflow_step
from chat_workflow.conversation_rules import DEFAULT_RULES
from chat_workflow.exceptions import ValidationError
from chat_workflow.file_artifact import TextFileArtifact
from chat_workflow.mixins import LLMValidated
from chat_workflow.rendering import Renderable

from ..design_spec import ComponentDesignSpec
from .componentjudgepayload import ComponentJudgePayload

# lucidlint: ignore-file record-shape the repair layer exchanges AST nodes, schema fragments and tuples with libcst/ast
# lucidlint: ignore-file assembly-class each repair threads code through its helpers in one ordered pass
# lucidlint: ignore-file complexity each repair is a branch per AST case in one pass
# lucidlint: ignore-file large-function the deterministic validator is the ordered repair chain; splitting scatters it
# lucidlint: ignore-file duplicate-block the repair branches repeat apply-reparse-keep, which is the loop
# lucidlint: ignore-file swallow exec of generated code can fail arbitrarily; the AST fallback is the surface

_BASE_MODEL_SOURCES = frozenset(
    {
        "pydantic",
        "chat_workflow",
        "chat_workflow.mixins",
        "chat_workflow.file_artifact",
        # Renderable is a BaseModel; a nested record that renders inherits it.
        "chat_workflow.rendering",
    }
)

def _basemodel_class_names(tree: ast.AST) -> set[str]:
    """Names bound to BaseModel (or a mixin that subclasses it)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in _BASE_MODEL_SOURCES:
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _BASE_MODEL_SOURCES:
                    names.add(alias.asname or alias.name.rsplit(".", 1)[-1])
    return names


def _strip_markdown_fences(code: str) -> str:
    """Drop a Markdown fence wrapping the module, if the model added one."""
    text = code.strip()
    if not text.startswith("```"):
        return code
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines) + "\n"


def _ruff_executable() -> str | None:
    """Return the ruff binary for this environment, if present."""
    venv_ruff = Path(sys.executable).with_name("ruff")
    if venv_ruff.exists():
        return str(venv_ruff)
    return shutil.which("ruff")


def _ruff_config() -> Path | None:
    """Find the ruff config generated code is held to.

    The package lives under ``packages/<name>/src/``, so the repo root is not a
    fixed number of parents away. Ruff stops at the nearest ``pyproject.toml``
    even when it carries no ``[tool.ruff]`` section, which would silently drop
    the project's rule set — so pass the nearest config that has one.
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "pyproject.toml"
        if candidate.is_file() and "[tool.ruff]" in candidate.read_text(encoding="utf-8"):
            return candidate
    return None


def _ruff_violations(code: str) -> list[str]:
    """Run ``ruff check`` on the generated module and return its diagnostics.

    Uses the repository's ``pyproject.toml`` so generated code is held to the
    same standard as the codebase. Ruff is required: a missing binary is a
    configuration error, never a silent pass.
    """
    ruff = _ruff_executable()
    if ruff is None:
        raise ValidationError(
            "ruff is required to validate generated code but was not found. "
            "Install it in the environment that generates components."
        )

    config = _ruff_config()
    args = [
        ruff,
        "check",
        "--output-format=concise",
        "--stdin-filename",
        "generated_component.py",
        "-",
    ]
    if config is not None:
        args[1:1] = ["--config", str(config)]
    try:
        proc = subprocess.run(
            args,
            input=code,
            text=True,
            capture_output=True,
            cwd=config.parent if config else None,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"ruff could not run: {exc}"]

    if proc.returncode == 0:
        return []
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _ruff_rewrite(code: str, command: list[str]) -> str:
    """Run a ruff rewriting command over *code*; keep the input on failure."""
    ruff = _ruff_executable()
    if ruff is None:
        return code
    config = _ruff_config()
    args = [ruff, *command, "--stdin-filename", "generated_component.py", "-"]
    if config is not None:
        args[1:1] = ["--config", str(config)]
    try:
        proc = subprocess.run(
            args,
            input=code,
            text=True,
            capture_output=True,
            cwd=config.parent if config else None,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return code
    if proc.returncode != 0 or not proc.stdout.strip():
        return code
    return proc.stdout


def _ruff_import_sort(code: str) -> str:
    """Sort the import block with ruff, mechanically.

    Import order is not a semantic decision; a model should not spend an
    output retry on it. Returns the original code when ruff is unavailable or
    the module does not parse.
    """
    return _ruff_rewrite(code, ["check", "--fix", "--select", "I"])


def _ruff_format(code: str) -> str:
    """Format the module the way the repository formats its own code.

    ``ruff format`` wraps long expressions at the line limit, which is what a
    model gets wrong most often when it joins a condition onto one line. It is
    deterministic, so running it is cheaper than a retry. Returns the original
    code when ruff is unavailable or the module does not parse.
    """
    return _ruff_rewrite(code, ["format"])


def _annotation_names(node: ast.AST | None) -> set[str]:
    """Return every class name mentioned in an annotation.

    Handles ``Model``, ``list[Model]``, ``Model | None`` and string forward
    references (including ``list["Model"]``).
    """
    if node is None:
        return set()

    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            try:
                inner = ast.parse(sub.value, mode="eval").body
            except SyntaxError:
                continue
            names |= _annotation_names(inner)
    return names


def _class_name(cls: object) -> str:
    """Return the name of a runtime class or an AST class node."""
    if isinstance(cls, type):
        return cls.__name__
    return getattr(cls, "name", "")


def _class_node(tree: ast.AST, name: str) -> ast.ClassDef | None:
    """The class definition called *name* in *tree*, or None."""
    return next(
        (candidate for candidate in ast.walk(tree) if isinstance(candidate, ast.ClassDef) and candidate.name == name),
        None,
    )


def _uses_llm_validated(main_cls: object, tree: ast.AST) -> bool:
    """True when the primary model inherits ``LLMValidated``."""
    if isinstance(main_cls, type) and issubclass(main_cls, LLMValidated):
        return True
    name = _class_name(main_cls)
    node = _class_node(tree, name)
    if node is None:
        return False
    return any(
        isinstance(base, ast.Name)
        and base.id in {"LLMValidated", "FileArtifact", "TextFileArtifact", "BinaryFileArtifact"}
        for base in node.bases
    )


def _non_renderable_models(
    models: list[Any],
    tree: ast.AST,
    *,
    runtime_available: bool,
) -> list[str]:
    """Generated model classes that cannot render their public fields."""
    if runtime_available:
        return sorted(
            model.__name__
            for model in models
            if isinstance(model, type) and not issubclass(model, Renderable)
        )
    # AST fallback: resolve the renderable base classes through module classes.
    renderable_bases = {"Renderable", "LLMValidated", "FileArtifact", "TextFileArtifact", "BinaryFileArtifact"}
    nodes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    renderable = set(renderable_bases)
    changed = True
    while changed:
        changed = False
        for name, node in nodes.items():
            if name in renderable:
                continue
            bases = {
                base.id
                if isinstance(base, ast.Name)
                else base.attr
                if isinstance(base, ast.Attribute)
                else ""
                for base in node.bases
            }
            if bases & renderable:
                renderable.add(name)
                changed = True
    return sorted(_class_name(model) for model in models if _class_name(model) not in renderable)


def _returned_model_names(
    workflow_methods: list[ast.FunctionDef | ast.AsyncFunctionDef],
    base_names: set[str],
) -> set[str]:
    """Return every BaseModel the workflow steps declare as a return type."""
    returned: set[str] = set()
    for node in workflow_methods:
        returned |= _annotation_names(node.returns) & base_names
    return returned


def _is_plain_data_type(node: ast.ClassDef) -> bool:
    """True for an Enum, dataclass, or TypedDict — a valid field type."""
    for base in node.bases:
        name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", "")
        if name in {
            "Enum",
            "StrEnum",
            "IntEnum",
            "TypedDict",
            "NamedTuple",
            "str",
            "int",
            "float",
            "bool",
            "list",
            "dict",
            "set",
            "tuple",
            "bytes",
        }:
            return True
    return any(
        (isinstance(d, ast.Name) and d.id == "dataclass") or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
        for d in node.decorator_list
    )


def _is_all_optional(node: ast.ClassDef | None) -> bool:
    """True when every public field of a model has a default."""
    if node is None:
        return False
    fields = [
        statement
        for statement in node.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and not statement.target.id.startswith("_")
        and "ClassVar" not in _annotation_names(statement.annotation)
    ]
    return bool(fields) and all(_field_has_default(statement) for statement in fields)


def _field_has_default(statement: ast.AnnAssign) -> bool:
    """True when the annotated field has a default value."""
    value = statement.value
    if value is None:
        return False
    if isinstance(value, ast.Call):
        name = value.func.id if isinstance(value.func, ast.Name) else getattr(value.func, "attr", "")
        if name == "Field":
            if any(keyword.arg in {"default", "default_factory"} for keyword in value.keywords):
                return True
            if value.args:
                first = value.args[0]
                return not (isinstance(first, ast.Constant) and first.value is Ellipsis)
            return False
    return True


def _has_default_value(call: ast.Call, first_is_ellipsis: bool) -> bool:
    """True when a ``Field(...)`` call gives the field a default value.

    ``Field(...)`` with an ellipsis is required. A positional value other than
    the ellipsis, or a ``default``/``default_factory`` keyword, makes the field
    optional, so its validation constraints are the caller's choice.
    """
    has_default_keyword = any(keyword.arg in {"default", "default_factory"} for keyword in call.keywords)
    return not first_is_ellipsis and (bool(call.args) or has_default_keyword)


def _plain_nested_types(node: ast.ClassDef | None, plain_names: set[str]) -> list[str]:
    """Field annotations that name a plain class the module defines.

    ``plain_names`` are the module's class definitions that are not a
    BaseModel; a field annotation that names one of them compiles but fails
    when Pydantic builds the schema.
    """
    if node is None:
        return []
    found: set[str] = set()
    for statement in node.body:
        if not isinstance(statement, ast.AnnAssign):
            continue
        found |= _annotation_names(statement.annotation) & plain_names
    return sorted(found)


def _resolve_primary_model(
    workflow_methods: list[ast.FunctionDef | ast.AsyncFunctionDef],
    returned: set[str],
    class_nodes: dict[str, ast.ClassDef],
    base_names: set[str],
) -> str | None:
    """Return the artifact the component owns, if its methods identify one.

    A component may have several workflow steps — create, update, and so on.
    They normally return the same model, which is the artifact. A method may
    also return an auxiliary type the artifact uses. Two models that are
    neither the same nor reachable from one another belong to different
    components.
    """
    if not returned:
        return None
    if len(returned) == 1:
        return next(iter(returned))

    reachable = {name: _reachable_model_names(name, class_nodes, base_names) for name in returned}
    roots = [name for name in sorted(returned) if all(other in reachable[name] for other in returned)]
    if roots:
        return roots[0]

    # No model contains the others; the one most methods return is the
    # artifact, as in a create/update pair that also returns a helper type.
    counts = {name: sum(1 for node in workflow_methods if name in _annotation_names(node.returns)) for name in returned}
    best = max(counts.values())
    leaders = [name for name, count in counts.items() if count == best]
    if len(leaders) == 1:
        return leaders[0]
    raise ValidationError(
        "Workflow steps return independent BaseModel types "
        f"({', '.join(sorted(returned))}). A component owns one artifact; "
        "its methods may return that artifact or a type it uses, but not a "
        "second independent artifact."
    )


def _reachable_model_names(
    primary: str,
    class_nodes: dict[str, ast.ClassDef],
    base_names: set[str],
) -> set[str]:
    """Return the primary model plus every BaseModel reachable through fields."""
    reachable: set[str] = {primary}
    queue = [primary]
    while queue:
        name = queue.pop()
        node = class_nodes.get(name)
        if node is None:
            continue
        for statement in node.body:
            if not isinstance(statement, ast.AnnAssign):
                continue
            for reference in _annotation_names(statement.annotation) & base_names:
                if reference not in reachable:
                    reachable.add(reference)
                    queue.append(reference)
    return reachable


def _turns_chat_off(keyword: ast.keyword) -> bool:
    """True for a step decorator's ``chat=False`` option."""
    return keyword.arg == "chat" and isinstance(keyword.value, ast.Constant) and keyword.value.value is False


def _workflow_kind(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool]:
    """Return ``(is_atomic, is_chat_off)`` for a workflow step."""
    is_atomic = False
    is_chat_off = False
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Name):
            name = target.id
        elif isinstance(target, ast.Attribute):
            name = target.attr
        else:
            name = None
        if name == "atomic_workflow_step":
            is_atomic = True
        if isinstance(decorator, ast.Call):
            for kw in decorator.keywords:
                if _turns_chat_off(kw):
                    is_chat_off = True
    return is_atomic, is_chat_off


def _is_workflow_step(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when the method is decorated with an atomic or composite step."""
    return any(
        (isinstance(d, ast.Name) and d.id in ("atomic_workflow_step", "composite_workflow_step"))
        or (
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Name)
            and d.func.id in ("atomic_workflow_step", "composite_workflow_step")
        )
        for d in node.decorator_list
    )


def _is_field_validator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when the method is decorated with ``@field_validator``."""
    return any(
        (isinstance(d, ast.Name) and d.id == "field_validator")
        or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "field_validator")
        for d in node.decorator_list
    )


def _is_model_validator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when the method is decorated with ``@model_validator``."""
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Name) and target.id == "model_validator":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "model_validator":
            return True
    return False


def _model_validator_field_name(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str | None:
    """Return the field name passed to ``@model_validator('field')``, if any.

    ``model_validator`` does not take a field name. Models reach for it when
    they mean ``field_validator``; the resulting code parses but raises at
    import time, so it must be rejected deterministically.
    """
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        target = decorator.func
        if not (isinstance(target, ast.Name) and target.id == "model_validator"):
            continue
        for argument in decorator.args:
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                return argument.value
    return None


def _is_docstring(statement: ast.stmt) -> bool:
    """True when the statement is a bare string literal (a docstring)."""
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def _is_ellipsis(statement: ast.stmt) -> bool:
    """True when the statement is a bare ``...`` expression."""
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and statement.value.value is Ellipsis
    )


def _description_text(keyword: ast.keyword) -> str | None:
    """The text of a ``description=`` keyword, when it is one string."""
    if keyword.arg != "description" or not isinstance(keyword.value, ast.Constant):
        return None
    return keyword.value.value if isinstance(keyword.value.value, str) else None


def _sentences(text: str) -> list[str]:
    """Split text on sentence boundaries, keeping abbreviations intact enough.

    Punctuation is the boundary that matters here: a run that only exists
    because two sentences were concatenated is not a repeated phrase.
    """
    return [part for part in re.split(r"(?<=[.!?;:])\s+|\n+", text) if part.strip()]


def _shared_phrase(first: str, second: str, size: int = 6) -> str | None:
    """Return a shared run of *size* consecutive words, or ``None``.

    The run must sit inside a single sentence of each text. Comparing whole
    texts lets punctuation-stripped fragments such as "the user. 'Owner'"
    masquerade as a repeated phrase, which made the check fire on hand-written
    documentation that merely shared a sentence opening.
    """
    second_sentences = [_words(sentence) for sentence in _sentences(second)]
    grams: set[str] = set()
    for sentence_words in second_sentences:
        for i in range(len(sentence_words) - size + 1):
            grams.add(" ".join(sentence_words[i : i + size]))
    if not grams:
        return None
    for sentence in _sentences(first):
        first_words = _words(sentence)
        if len(first_words) < size:
            continue
        for i in range(len(first_words) - size + 1):
            phrase = " ".join(first_words[i : i + size])
            if phrase in grams:
                return phrase
    return None


def _words(text: str) -> list[str]:
    """Normalise a sentence to lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _repository_root() -> Path:
    """The workspace root that holds the source packages generated modules import."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "pyproject.toml"
        if candidate.is_file() and "[tool.uv.workspace]" in candidate.read_text(encoding="utf-8"):
            return parent
    return Path.cwd()


def _import_failure(code: str, cache: dict[str, str | None]) -> str | None:
    """Import the module the way a caller will, and return the real traceback.

    Predicting an import error with AST analysis reproduces the interpreter
    badly. A missing module, a missing name, a decorator that raises, a Pydantic
    schema that cannot be built — all of it surfaces here, in the interpreter's
    own words, and the model gets those words as a retry.

    Runs in a subprocess so module-level side effects and hangs cannot take the
    validator with them. Relative imports are only valid inside a package, so
    framework source (which has them) is skipped.

    The result — success or the exact traceback — is cached by content digest,
    so re-validating the same module does not spawn another interpreter.
    """
    digest = hashlib.sha256(code.encode()).hexdigest()
    if digest in cache:
        return cache[digest]
    if any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(ast.parse(code))):
        return None
    # A traceback's final lines carry the exception chain; earlier frames are noise.
    traceback_lines = 20
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "generated.py"
        path.write_text(code, encoding="utf-8")
        root = str(_repository_root())
        env = dict(os.environ)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{root}{os.pathsep}{existing}" if existing else root
        try:
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("importprobe.py")), str(path)],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
            )
        except subprocess.TimeoutExpired:
            failure = "importing the module timed out after 30 seconds"
            cache[digest] = failure
            return failure
    if completed.returncode == 0:
        cache[digest] = None
        return None
    lines = [line for line in completed.stderr.strip().splitlines() if line.strip()]
    failure = "\n".join(lines[-traceback_lines:])
    cache[digest] = failure
    return failure


def _assigns_name(target: ast.expr, name: str) -> bool:
    """True when an assignment target binds *name*."""
    return isinstance(target, ast.Name) and target.id == name


def _assigned_value(node: ast.stmt, name: str) -> ast.expr | None:
    """The value assigned to *name* in one class body statement."""
    if isinstance(node, ast.AnnAssign) and _assigns_name(node.target, name):
        return node.value
    if isinstance(node, ast.Assign) and any(_assigns_name(target, name) for target in node.targets):
        return node.value
    return None


def _declared_rules(code: str) -> list[list[str]]:
    """Every `_validation_rules` list a class in *code* declares."""
    tree = ast.parse(code)
    declarations: list[list[str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for child in node.body:
            value = _assigned_value(child, "_validation_rules")
            if value is None:
                continue
            if not isinstance(value, ast.List):
                raise ValueError("`_validation_rules` must be a list of strings.")
            rules: list[str] = []
            for element in value.elts:
                if not isinstance(element, ast.Constant) or not isinstance(element.value, str):
                    raise ValueError("Every `_validation_rules` entry must be a string.")
                rules.append(element.value)
            declarations.append(rules)
    return declarations


def _validation_rules_error(code: str, expected: list[str]) -> str | None:
    """The generated rules must be the design spec's non-deterministic criteria.

    Domain-knowledge criteria are proposed and agreed during the domain-spec
    conversation. A deterministic criterion is evaluated in code; the judged
    list may omit it, but every entry it does carry must be an agreed criterion,
    in the same order and words, with nothing added.
    """
    try:
        declarations = _declared_rules(code)
    except (SyntaxError, ValueError) as exc:
        return f"The generated `_validation_rules` could not be read: {exc}"
    if len(declarations) > 1:
        return f"Only the primary model may declare `_validation_rules`; {len(declarations)} classes declare them."
    actual = declarations[0] if declarations else []
    extra = [rule for rule in actual if rule not in expected]
    present = [rule for rule in actual if rule in expected]
    out_of_order = present != [rule for rule in expected if rule in present]
    if not extra and not out_of_order:
        return None
    detail: list[str] = []
    if extra:
        detail.append("added: " + "; ".join(extra))
    if out_of_order:
        detail.append("the entries are not in the design spec's order")
    return (
        "The generated `_validation_rules` must contain the non-deterministic "
        "entries from the design spec's `what_good_looks_like`, verbatim and "
        "in the same order. Do not add, reword, reorder, or merge entries, and "
        "evaluate deterministic criteria with a field constraint or "
        "`@model_validator` instead of listing them here; domain-knowledge "
        "criteria are agreed during the domain-spec conversation. "
        + "\n".join(detail)
    )


def _rules_match_the_design(
    artifact: ComponentSourceCode,
    step_inputs: dict[str, Any],  # lucidlint: ignore record-shape the step's inputs are its parameters
) -> str | None:
    """The file-step check: rules are the agreed criteria, not new ones."""
    design = step_inputs.get("design_spec")
    if not isinstance(design, ComponentDesignSpec):
        return None
    return _validation_rules_error(artifact.text, design.domain_spec.what_good_looks_like)


class ComponentSourceCode(TextFileArtifact):
    """Python source code for one chat-workflow business component."""

    extension: ClassVar[str] = ".py"
    media_type: ClassVar[str] = "text/x-python"
    transport: ClassVar[str] = "tool"
    # Import results keyed by content digest: rebuilding or re-validating the
    # same module reuses the verdict instead of spawning another interpreter.
    _loadable_cache: ClassVar[dict[str, str | None]] = {}
    # Deterministic unit tests set this: they assert the rules, and two tests
    # exercise the import itself.
    _skip_import_check: ClassVar[bool] = False
    content_instructions: ClassVar[str] = (
        "Create the module for the component: its artifact model and its workflow step."
    )

    _validation_rules: ClassVar[list[str]] = [
        "For a chat-on step, REJECT if the workflow docstring duplicates the "
        "step's inputs or output: restating the class docstring, enumerating "
        "the model's fields, or repeating a field description. A "
        "conversation-only docstring may name the artifact once. A chat-off "
        "step's docstring is prompt instructions and may name fields or list "
        "what to produce. A chat-on step may have no docstring at all: the "
        "framework's default prompt runs the conversation.",
        "For a chat-on step, REJECT if the conversation skill contradicts a "
        "conversation rule that applies to it: a rule in `conversation_rules`, "
        "or a rule the step declares in its `conversation_validation_rules`.",
        "REJECT a brief that makes the conversation deterministic — a fixed "
        "question-and-answer script, or a sequence with no judgement left to "
        "the agent. Deterministic control flow belongs in code, not in a "
        "brief.",
        "A rule must be satisfiable with what the user can reasonably supply in "
        "the conversation. REJECT a rule that demands an identifier the user "
        "would not have — a last name, an email address, an employee number — "
        "when a name they already gave identifies the person in their context.",
        "A _validation_rules entry must be judgeable from the generated "
        "model's own fields, or from information in the conversation skill. "
        "REJECT a rule that depends on a fact neither the artifact nor the "
        "conversation skill carries — evidence that a named owner attended, "
        "chronological order when there is no order or timestamp field, a "
        "decision matched to a topic when nothing links them. The fix is the "
        "field that carries the fact, or no rule; an unsatisfiable rule burns "
        "the conversation.",
        "A deterministic rule must be evaluated deterministically. A rule a "
        "program can decide exactly — a field is present, a date has a format, "
        "an owner is not empty — belongs in a field constraint or "
        "`@model_validator`, not in `_validation_rules`, and is judged by "
        "code, not by the LLM judge.",
        "REJECT a per-field rule that demands facts the artifact does not carry "
        "— which product, the target audience, the budget, a format — as proof "
        "of quality. A whole-artifact criterion ('someone who missed the meeting "
        "can understand it') is a rule about the artifact, not a demand on "
        "every item's description.",
        "REJECT a rule that turns one example from the conversation into a "
        "universal constraint — a place named 'Zoom', one date, one person's "
        "name. A rule holds for every valid artifact; the conversation's "
        "example is data, not a constraint. A rule that rejects a valid, "
        "different value (an empty action-items list, another room) is wrong.",
        "A generated step returns the result from what the user gave. A "
        "_validation_rules entry judges quality; it is never a reason to refuse "
        "a result when the user has nothing more to add.",
        "REJECT if the model mixes the artifact with cross-cutting concerns "
        "that are not part of it — for example notification, scheduling, "
        "storage, tenancy, audit, or delivery state — or with an unrelated "
        "sub-artifact or utility. The examples are illustrative, not "
        "exhaustive. All fields and helpers must serve the one artifact. On a "
        "workflow component class, the framework's `BlobSyncMixin` and a "
        "`@composite_workflow_step` that assembles the workflow are plumbing "
        "for that class, not cross-cutting concerns.",
        "REJECT if the class docstring describes the model's fields, structure, or validation rules.",
        "A generated `@atomic_workflow_step` method — not a "
        "`@composite_workflow_step` — may omit its docstring; the default "
        "prompt runs its conversation. If the method has one, it describes "
        "that method's conversation procedure only. The class docstring "
        "describes the model, not a conversation; a composite step is not "
        "judged by this rule.",
        "If a generated step declares a conversation checklist, it complements "
        "the step's docstring rather than paraphrasing it, and each rule in the "
        "declared checklist names a behaviour the judge can falsify. A step "
        "with no declared checklist is not rejected for that absence.",
    ]
    _validation_rules_heading: ClassVar[str] = "Generated code validation rules"

    @override
    def _judge_payload(self) -> str:
        """The module and the conversation rules that apply to it."""
        payload: ComponentJudgePayload = {
            "path": str(self.path),
            "media_type": self.media_type,
            "description": self.description,
            "content": self.text,
            "conversation_rules": [
                f"[{criterion.label}] {criterion.description}" for criterion in DEFAULT_RULES
            ],
        }
        return json.dumps(payload, indent=2)

    @classmethod
    @override
    def clean_content(cls, content: str) -> str:
        """Strip a fence, sort imports, and format the module."""
        code = _strip_markdown_fences(content)
        code = _ruff_import_sort(code)
        formatted = _ruff_format(code)
        if formatted != code and not _ruff_violations(formatted):
            code = formatted
        return code if code.endswith("\n") else code + "\n"

    @classmethod
    @override
    def validate_content(cls, content: str | bytes) -> str | None:
        """Programmatic validation before LLM-judged rules.

        Syntax check, runtime BaseModel subclass check (resolves indirect
        inheritance like LLMValidated → BaseModel), public workflow step,
        return type check, and business validation presence check.
        """
        code = content if isinstance(content, str) else content.decode("utf-8", "replace")

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            lines = code.splitlines()
            offending = ""
            if e.lineno and 0 < e.lineno <= len(lines):
                offending = lines[e.lineno - 1]
            raise ValidationError(
                f"Generated code is not valid Python: {e}. "
                f"Offending line {e.lineno}: {offending!r}. "
                "Write plain ASCII Python: no Markdown fences, full-width "
                "characters, or non-ASCII punctuation."
            ) from e

        tuple_fields = sorted(
            {
                node.target.id
                for cls in ast.walk(tree)
                if isinstance(cls, ast.ClassDef)
                for node in cls.body
                if isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and "ClassVar" not in _annotation_names(node.annotation)
                and any(
                    (isinstance(sub, ast.Name) and sub.id in {"tuple", "Tuple"})
                    or (isinstance(sub, ast.Attribute) and sub.attr in {"tuple", "Tuple"})
                    for sub in ast.walk(node.annotation)
                )
            }
        )
        if tuple_fields:
            raise ValidationError(
                "Generated fields must not use tuple[...] or typing.Tuple[...]: the strict answer "
                "schema rejects prefixItems. Use list[...] (a bounded list if "
                "the length is fixed): " + ", ".join(tuple_fields)
            )

        # A no-op validator is worse than no validator: the rule it was meant
        # to enforce is silently unenforced, and the judge has to catch it.
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not _is_model_validator(node):
                continue
            field_name = _model_validator_field_name(node)
            if field_name:
                raise ValidationError(
                    f"@model_validator('{field_name}') is not valid: "
                    "model_validator does not take a field name. Use "
                    f"@field_validator('{field_name}') for a single-field "
                    "check, or @model_validator(mode='after') for a check "
                    "across fields."
                )
            if any(isinstance(sub, ast.Pass) for sub in ast.walk(node)):
                raise ValidationError(
                    f"@model_validator '{node.name}' contains a no-op 'pass'. "
                    "A validator must enforce its rule: raise ValueError with a "
                    "specific message, or remove the validator and the "
                    "_validation_rules entry it was meant to enforce."
                )

        # A field validator is a classmethod: it takes `cls`, not `self`.
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not _is_field_validator(node):
                continue
            args = [*node.args.args, *node.args.kwonlyargs]
            if args and args[0].arg == "self":
                raise ValidationError(
                    f"@field_validator '{node.name}' takes `self`; a field "
                    "validator is a classmethod, so change it to "
                    f"`def {node.name}(cls, value):`."
                )

        # Find BaseModel subclasses — try runtime issubclass first, fall back to AST
        defined_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        try:
            namespace: dict = {}
            exec(compile(tree, filename="<generated>", mode="exec"), namespace)
            base_model_subclasses = [
                obj
                for obj in namespace.values()
                if isinstance(obj, type)
                and obj.__name__ in defined_names
                and obj is not BaseModel
                and issubclass(obj, BaseModel)
            ]
            runtime_available = True
        except Exception:
            # AST fallback: resolve which imports bring BaseModel subtypes into scope
            known_basemodel_names = _basemodel_class_names(tree)

            base_model_subclasses = [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef)
                and any(isinstance(base, ast.Name) and base.id in known_basemodel_names for base in node.bases)
            ]
            runtime_available = False

        if len(base_model_subclasses) == 0:
            raise ValidationError("Generated code must define at least one BaseModel subclass")

        # Find workflow steps (@atomic_workflow_step / @composite_workflow_step).
        # A private step is still a step: its return type is a type the
        # component uses, not a second artifact.
        all_workflow_methods = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_workflow_step(node)
        ]
        workflow_methods = [node for node in all_workflow_methods if not node.name.startswith("_")]

        if len(workflow_methods) == 0:
            raise ValidationError(
                "Generated code must have at least one public method decorated with "
                "@atomic_workflow_step or @composite_workflow_step (imported from chat_workflow)"
            )

        artifact_class_names = {obj.__name__ if isinstance(obj, type) else obj.name for obj in base_model_subclasses}
        artifact_steps = [
            child
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name in artifact_class_names
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not child.name.startswith("_")
            and _is_workflow_step(child)
        ]
        if not artifact_steps:
            raise ValidationError(
                "Generated code must define its public workflow step on the "
                "artifact class ("
                + ", ".join(sorted(artifact_class_names))
                + "), as an @atomic_workflow_step method. A module-level step "
                "or a step on a helper class is not the component's workflow."
            )

        # One artifact: the model the workflow steps produce. Other models
        # are auxiliary — a nested value object reachable through the
        # artifact's fields, or a type a method uses or returns.
        base_names = {_class_name(cls) for cls in base_model_subclasses}
        class_nodes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        returned = _returned_model_names(all_workflow_methods, base_names)
        primary_name = _resolve_primary_model(all_workflow_methods, returned, class_nodes, base_names)
        if primary_name is None:
            if len(base_names) > 1:
                raise ValidationError(
                    "Generated code defines multiple BaseModel subclasses "
                    f"({', '.join(sorted(base_names))}) but no workflow step "
                    "returns one. A component must have exactly one primary "
                    "artifact."
                )
            primary_name = next(iter(base_names))

        used = set(returned) | {primary_name}
        for node in all_workflow_methods:
            for argument in node.args.args:
                used |= _annotation_names(argument.annotation) & base_names
        for name in list(used):
            used |= _reachable_model_names(name, class_nodes, base_names)
        independent = sorted(base_names - used)
        if independent:
            raise ValidationError(
                "Generated code defines BaseModel(s) outside the primary "
                f"artifact '{primary_name}': {', '.join(independent)}. A "
                "component owns one artifact. Other models must be a field of "
                "the artifact (directly or through another nested model), or a "
                "type its methods use or return; otherwise split them into a "
                "separate component."
            )

        main_cls = next(cls for cls in base_model_subclasses if _class_name(cls) == primary_name)

        # AST checks for the primary model's required strings and descriptions.
        # They run even when runtime introspection falls back (forward-ref
        # annotations can make Pydantic's model rebuild fail), and they raise,
        # so the model sees the error instead of the framework rewriting it.
        primary_node = class_nodes.get(primary_name)
        if primary_node is not None:
            missing_min_length: list[str] = []
            tuple_descriptions: list[str] = []
            for statement in primary_node.body:
                if not (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)):
                    continue
                annotation = statement.annotation
                is_str = (isinstance(annotation, ast.Name) and annotation.id == "str") or (
                    isinstance(annotation, ast.Constant) and annotation.value == "str"
                )
                if not is_str:
                    continue
                call = statement.value
                if not isinstance(call, ast.Call):
                    continue
                if not (isinstance(call.func, ast.Name) and call.func.id == "Field"):
                    continue
                has_ellipsis = bool(
                    call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value is Ellipsis
                )
                if _has_default_value(call, has_ellipsis):
                    continue
                if not any(kw.arg == "min_length" for kw in call.keywords):
                    missing_min_length.append(statement.target.id)
                if any(kw.arg == "description" and isinstance(kw.value, ast.Tuple) for kw in call.keywords):
                    tuple_descriptions.append(statement.target.id)
            if tuple_descriptions:
                raise ValidationError(
                    "Field description= must be one string, not a tuple. Wrap the "
                    "text with implicit concatenation (adjacent string literals, "
                    "no commas). Fields: " + ", ".join(tuple_descriptions)
                )
            if missing_min_length:
                raise ValidationError(
                    "Required string field(s) must declare min_length=1 "
                    "(or min_length=0 if empty is intentionally allowed): " + ", ".join(missing_min_length)
                )

        if runtime_available and isinstance(main_cls, type):
            missing_min_length = [
                name
                for name, field in main_cls.model_fields.items()
                if field.is_required()
                and field.annotation is str
                and not any(getattr(meta, "min_length", None) is not None for meta in field.metadata)
            ]
            if missing_min_length:
                raise ValidationError(
                    "Required string field(s) must declare min_length=1 "
                    "(or min_length=0 if empty is intentionally allowed): " + ", ".join(missing_min_length)
                )

        plain_names = {
            name
            for name, node in class_nodes.items()
            if name not in base_names and name != primary_name and not _is_plain_data_type(node)
        }
        inaccessible = _plain_nested_types(class_nodes.get(primary_name), plain_names)
        if inaccessible:
            raise ValidationError(
                "Field type(s) must be Pydantic models, not plain classes: "
                + ", ".join(inaccessible)
                + ". That class must inherit LLMValidated (or BaseModel) "
                "so it can be a field of the artifact."
            )

        all_optional = [name for name in sorted(base_names - {primary_name}) if _is_all_optional(class_nodes.get(name))]
        if all_optional:
            raise ValidationError(
                "Nested model(s) must require at least one field: "
                + ", ".join(all_optional)
                + ". A model whose fields are all optional accepts an empty "
                "object, which is never an item of the artifact."
            )

        for node in workflow_methods:
            is_atomic, _ = _workflow_kind(node)
            if not is_atomic:
                continue
            body = node.body
            if body and _is_docstring(body[0]):
                body = body[1:]  # allow a docstring
            if not (len(body) == 1 and _is_ellipsis(body[0])):
                raise ValidationError(f"@atomic_workflow_step method '{node.name}' must have a body of exactly '...'")

        # Check that at least one method returns the class type
        main_cls_name = main_cls.__name__ if isinstance(main_cls, type) else main_cls.name
        main_cls_node = _class_node(tree, main_cls_name)
        class_docstring = ast.get_docstring(main_cls_node) if main_cls_node else None
        field_descriptions: dict[str, str] = {}
        if runtime_available and isinstance(main_cls, type):
            field_descriptions = {name: (field.description or "") for name, field in main_cls.model_fields.items()}
        elif main_cls_node is not None:
            for node in main_cls_node.body:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    call = node.value
                    if not isinstance(call, ast.Call):
                        continue
                    for kw in call.keywords:
                        description = _description_text(kw)
                        if description is not None:
                            field_descriptions[node.target.id] = description

        if runtime_available and isinstance(main_cls, type):
            field_names = list(main_cls.model_fields)
        elif main_cls_node is not None:
            field_names = [
                node.target.id
                for node in main_cls_node.body
                if isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and not node.target.id.startswith("_")
                and not (
                    isinstance(node.annotation, ast.Subscript)
                    and isinstance(node.annotation.value, ast.Name)
                    and node.annotation.value.id == "ClassVar"
                )
                and not (isinstance(node.annotation, ast.Name) and node.annotation.id == "ClassVar")
            ]
        else:
            field_names = []

        missing_descriptions = []
        tuple_descriptions = []
        for name in field_names:
            description = field_descriptions.get(name, "")
            if not isinstance(description, str):
                tuple_descriptions.append(name)
                continue
            if not description.strip():
                missing_descriptions.append(name)
        if tuple_descriptions:
            raise ValidationError(
                "Field description= must be one string, not a tuple. Wrap the "
                "text with implicit concatenation (adjacent string literals, "
                "no commas). Fields: " + ", ".join(tuple_descriptions)
            )
        if missing_descriptions:
            raise ValidationError(
                "Every field of the primary Pydantic model must pass a "
                "plain-English description= to Field(...). Missing: " + ", ".join(missing_descriptions)
            )

        for node in workflow_methods:
            is_atomic, is_chat_off = _workflow_kind(node)
            if not is_atomic or is_chat_off:
                # Only a chat-on workflow step has a conversation prompt.
                # A chat-off or composite docstring is documentation.
                continue
            method_docstring = ast.get_docstring(node)
            if not method_docstring:
                continue
            phrase = _shared_phrase(class_docstring or "", method_docstring)
            if phrase:
                raise ValidationError(
                    f"Workflow docstring for '{node.name}' repeats the class docstring "
                    f"in the phrase {phrase!r}. The workflow docstring describes the "
                    "conversation only — what to ask, in what order, and when to stop — "
                    "not the artifact."
                )
            for field_name, description in field_descriptions.items():
                phrase = _shared_phrase(description, method_docstring)
                if phrase:
                    raise ValidationError(
                        f"Workflow docstring for '{node.name}' repeats the description "
                        f"of field '{field_name}' in the phrase {phrase!r}. Describe "
                        "the conversation, not what the model's fields mean."
                    )

        returns_class_type = any(main_cls_name in _annotation_names(n.returns) for n in workflow_methods)
        if not returns_class_type:
            raise ValidationError(
                f"Generated code must have a public workflow step with a return "
                f"type annotation of '{main_cls_name}' — e.g. "
                f"'def generate_from_chat(cls) -> {main_cls_name}'"
            )

        # The component must enforce a non-deterministic domain rule itself.
        def _assigns_validation_rules(node: ast.AST) -> bool:
            if isinstance(node, ast.Assign):
                targets: list[ast.expr] = list(node.targets)
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                return False
            return any(isinstance(t, ast.Name) and t.id == "_validation_rules" for t in targets)

        has_validation_rules = any(
            _assigns_validation_rules(node) for node in (main_cls_node.body if main_cls_node else [])
        )

        # A private attribute is not a rule. Pydantic treats
        # `_validation_rules: list[str]` as a private attribute, so the domain
        # judge collects nothing. The correct forms are `ClassVar[list[str]]`
        # or a bare `_validation_rules = [...]`.
        for node in main_cls_node.body if main_cls_node else []:
            if not isinstance(node, ast.AnnAssign):
                continue
            target = node.target
            if not (isinstance(target, ast.Name) and target.id == "_validation_rules"):
                continue
            annotation = node.annotation
            is_classvar = (isinstance(annotation, ast.Name) and annotation.id == "ClassVar") or (
                isinstance(annotation, ast.Subscript)
                and isinstance(annotation.value, ast.Name)
                and annotation.value.id == "ClassVar"
            )
            if not is_classvar:
                raise ValidationError(
                    "Declare `_validation_rules` as `ClassVar[list[str]]` (import "
                    "`ClassVar` from typing) or as a bare "
                    "`_validation_rules = [...]`. An annotated `list[str]` becomes "
                    "a Pydantic private attribute, so the rules are never "
                    "collected or judged."
                )

        uses_llm_validated = _uses_llm_validated(main_cls, tree)

        if not (has_validation_rules and uses_llm_validated):
            raise ValidationError(
                "The primary model must inherit LLMValidated and declare at "
                "least one _validation_rules entry for a non-deterministic "
                "domain business rule. Mechanical field constraints and "
                "@model_validator methods alone are not enough."
            )

        non_renderable = _non_renderable_models(
            base_model_subclasses,
            tree,
            runtime_available=runtime_available,
        )
        if non_renderable:
            raise ValidationError(
                "Every generated model class must be renderable and inherit "
                "Renderable or LLMValidated. Non-renderable classes: "
                + ", ".join(non_renderable)
                + ". Import Renderable from chat_workflow.rendering for nested records."
            )

        violations = _ruff_violations(code)
        if violations:
            source_lines = code.splitlines()
            details: list[str] = []
            for violation in violations[:10]:
                details.append(violation)
                match = re.match(r"generated_component\.py:(\d+):", violation)
                if match:
                    line_number = int(match.group(1))
                    if 0 < line_number <= len(source_lines):
                        details.append(f"    line {line_number}: {source_lines[line_number - 1]!r}")
            if any(": E501 " in violation for violation in violations):
                details.append(
                    "E501: a prose line may exceed the limit. Wrap the string "
                    "with implicit concatenation, or put `# ruff: noqa: E501` "
                    "at the top of the module — the repository's convention "
                    "for prompt text."
                )
            raise ValidationError(
                "Generated code must pass `ruff check`. The remaining violations are:\n" + "\n".join(details)
            )

        if not cls._skip_import_check:
            import_failure = _import_failure(code, cls._loadable_cache)
            if import_failure:
                raise ValidationError(
                    "Generated code fails when imported. Import framework types "
                    "from `chat_workflow` — for example "
                    "`from chat_workflow import atomic_workflow_step` — and other "
                    "packages from their installed names:\n" + import_failure
                )

    @property
    def code(self) -> str:
        """The module text. The artifact is the file; this is its content."""
        return self.text

    @atomic_workflow_step(chat=False, result_validator=_rules_match_the_design)
    @classmethod
    def generate(
        cls,
        design_spec: Annotated[
            ComponentDesignSpec,
            "Complete component design specification — domain understanding, "
            "Pydantic structure, and interaction context. The design is fully "
            "assembled; no further user input is needed.",
        ],
        *,
        output_path: Path,
    ) -> ComponentSourceCode:
        """Generate the module from the design spec: one LLMValidated class
        for the artifact, and a @atomic_workflow_step classmethod for the
        conversation that creates it.

        The class docstring is one sentence naming the artifact in the user's
        language — never its fields, structure, or validation rules. Example:
        `\"\"\"Structured meeting minutes.\"\"\"`

        Give the class a `create` method. Its parameters are exactly
        `design_spec.parameter_names`, in order, each typed `str`; use those
        names verbatim. Do not re-derive the snake_case, abbreviate, or drop
        words. The parameter name is the material name, so the parameter needs
        no `Annotated` description; keep the signature plain.
        The method carries no conversation docstring: the framework's default
        prompt runs the conversation, and the schema defines the result. The
        conversation has the input material; it does not ask the user for it
        again. Do not write a conversation procedure, restate the artifact,
        enumerate its fields, or describe the response protocol. Shape:

            from __future__ import annotations

            from typing import ClassVar

            from pydantic import Field

            from chat_workflow import LLMValidated, atomic_workflow_step

            class MinutesDraft(LLMValidated):
                \"\"\"Structured meeting minutes.\"\"\"

                _validation_rules: ClassVar[list[str]] = [
                    "<each non-deterministic what_good_looks_like entry, copied verbatim>",
                ]

                meeting_date: str = Field(
                    ..., min_length=1, description="When the meeting took place"
                )

                @atomic_workflow_step
                @classmethod
                def create(
                    cls,
                    meeting_notes: str,
                    attendee_list: str,
                ) -> MinutesDraft:
                    ...

        The design spec's domain_spec.fields and structure together define the
        model; if structure.fields is empty, derive the fields from
        domain_spec.fields. required_inputs is the material the step is given.
        `structure.base_class` is the base for the primary model (`LLMValidated`,
        imported from `chat_workflow`). `structure.nested_models` defines nested
        value objects: generate one class for each, with its own `base_class`
        (`Renderable`, imported from `chat_workflow.rendering`) and its fields;
        a field's `type_expr` may reference a nested model by name. Every
        generated model class must be renderable. Honour
        `structure.model_validators` and `structure.extra_imports` when they are
        set. Required string fields use
        `Field(..., min_length=1, description=...)`; the primary model's fields
        pass `description=` to `Field(...)`. When a field's Python name is
        domain jargon rather than a plain phrase the user would say, annotate
        its type with `Annotated[..., UserLabel("<the user's phrase>")]` (import
        `Annotated` from `typing` and `UserLabel` from `chat_workflow`), using
        the user-facing description from the design spec; plain field names
        need no label.

        The entry in the example is a placeholder, not a rule. The primary
        model's `_validation_rules` must contain the non-deterministic entries
        from `domain_spec.what_good_looks_like`, verbatim and in the same
        order. Do not add, drop, reword, merge, or convert a non-deterministic
        criterion to a `@model_validator` here. A deterministic entry — one a
        program can decide exactly — must instead be evaluated deterministically
        by a field constraint or `@model_validator`. Domain-knowledge criteria
        are proposed and agreed during the domain-spec conversation; by this
        step, the list is the full set. Each entry is a rule judgeable from the
        model's own fields; presentation, formatting, font, and layout are not
        fields, so do not write a rule about them.

        The generated code must satisfy the `Generated code validation rules`
        below. That section is the checkable list; this procedure does not
        restate it. Declare `_validation_rules` as `ClassVar[list[str]]` or a
        bare list.

        Nested value objects must inherit `Renderable` (imported from
        `chat_workflow.rendering`), and they must be fields of the primary
        model (directly or through another nested model) or a type the methods
        use or return; never define a second independent artifact in the same
        module. Define each nested value object before the primary model that
        references it; do not rely on a forward reference. Example:

            class ActionItem(Renderable):
                description: str = Field(..., description="What to do", min_length=1)
                owner: str = Field(..., description="Who owns it", min_length=1)

        Then `action_items: list[ActionItem] = Field(...)`. Every list of records must
        define the record's fields: for an action item, the action, the owner,
        the due date, and the status; for an agenda topic, the topic and its
        discussion. A list of anonymous objects with no fields cannot be filled
        by the conversation and is invalid. Import only packages available in
        this environment; do not invent third-party imports. A code-style or
        validation error is not a reason to stop: return the corrected module.
        """
        ...  # type: ignore[reportReturnType]  # the step decorator supplies the body
