# Code Generation

## TL;DR

The chat-workflow library does not use templates or AST-based code generation for new components. Instead, the LLM designs the component and emits raw Python code. The component's own deterministic validator formats the code with `ruff format` and holds it to `ruff check`; a violation is raised, and the model sees the exact rule and line through the output-retry loop. There is no silent AST repair and no auto-fix. The result is clean, lint-free Python written to disk.

The `chat_workflow/code_generator/` module provides helpers for this process:

- `verify_code(code)` -- format, then hold standalone generated code to `ruff check`
- `generate_code()` -- optional pass-through with libcst normalization
- `generate_field()` -- generates Pydantic field definition strings
- `generate_workflow_method()` -- generates `@atomic_workflow_step` / `@classmethod` boilerplate

A companion convention ("one class per file") keeps the generated codebase organized: each Pydantic model class lives in its own file named after the class.

---

## LLM-Generated Code

### The Approach

The `Component.create()` flow is the primary consumer of code generation. It works like this:

1. The LLM receives the full context of the component requirements (name, purpose, inputs, outputs, field types, validation rules, method signatures).
2. The LLM writes the module with the bound file editor tools (`create_file`, `view_file`, `replace_in_file`, `insert_in_file`, `undo_edit`) and ends its turn when the file is correct. The final message is not the source. The generated `_validation_rules` contain the non-deterministic entries from the design spec's `what_good_looks_like` verbatim; deterministic criteria are evaluated by field constraints or validators. Domain-knowledge criteria are agreed during the domain conversation, not invented here.
3. The framework reads the file and `ComponentSourceCode`'s deterministic validator formats it with `ruff format`, then checks it with `ruff check` and the framework's own AST rules. A failure is a `ValidationError`, which PydanticAI feeds back to the model as an output retry.
4. The model corrects the file with the same tools; the step succeeds only when the file on disk passes.
5. The validated file is the component's `code_path`.

The model does the semantic work (field types, docstrings, validation patterns). Every generated model class must render its public fields for confirmation: the primary artifact inherits `LLMValidated`, and nested records inherit `Renderable` from `chat_workflow.rendering`. When a field's Python name is domain jargon rather than a plain user phrase, the generated field carries a `UserLabel` annotation with the user's phrase; an unlabeled public field falls back to its name. `ruff format` does the deterministic formatting. `ruff check` is a **gate**, not a fixer: a violation goes back to the model, so the model — not the framework — changes the program. There is no AST repair pass and no `ruff check --fix`.

```
LLM designs component         Python source
         |
         v
ruff format                   deterministic, semantics-preserving
         |
         v
ruff check + AST rules        fail -> ValidationError -> model output retry
         |
         v
validated code                written to disk
```

### Example: LLM Output Before Verification

The LLM might emit something like this:

```python
from __future__ import annotations
from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class Criterion(BaseModel):
    name: str = Field(..., description="Name of this criterion")
    weight: float = Field(default=1.0, ge=0.0, le=10.0)
    description:str=Field(...,description="What this criterion measures")

    @atomic_workflow_step
    @classmethod
    def generate_from_chat(cls, context:str, session=None):
        """Generate criterion from chat conversation."""
        ...
```

Formatting differences (spacing, wrapping) are handled by `ruff format`. A real lint violation is fed back with its rule and line; the model fixes it.

### When to Use LLM-Generated Code

This approach is for generating new workflow component classes at runtime. It is not for:

- Writing framework code (that's done by hand, reviewed in PRs).
- Generating configuration files or data (those use Pydantic models directly).
- Producing one-off scripts (use the LLM interactively through `@atomic_workflow_step`).

---

## Code Verification with verify_code()

`verify_code()` is a standalone formatter/checker for callers outside the component pipeline. It lives in `chat_workflow/code_generator/`. The component pipeline itself uses the same format-then-check contract inside `ComponentSourceCode`'s deterministic validator, so a violation reaches the model through the output retry.

### How It Works

```python
from chat_workflow.code_generator import verify_code

raw_code = '''
from __future__ import annotations
from pydantic import BaseModel,Field


class Task(BaseModel):
    title:str=Field(...,description="Task title")
    done: bool = Field(default=False, description="Completion status")
'''

cleaned = verify_code(raw_code)
print(cleaned)
# Output: formatted, lint-clean Python
```

The function does the following:

1. Runs `ruff format` on the code. Formatting is deterministic and semantics-preserving.
2. Runs `ruff check` on the formatted code.
3. If ruff reports any violation, raises `RuntimeError` with the diagnostics; it does **not** run `ruff check --fix`.
4. On success, returns the formatted code.

There is no attempt loop: a lint violation is not something a formatter can decide. The caller — or the model that produced the code — corrects it.

### Signature

```python
def verify_code(code: str) -> str:
    """Format generated code, then hold it to ``ruff check``.

    Raises
    ------
    RuntimeError
        If ruff reports any violation.
    """
```

### Error Handling

When `verify_code()` raises, the message contains the ruff diagnostics, including the rule and line. That is the same text the model sees when the component validator rejects its output.

```python
try:
    cleaned = verify_code(bad_code)
except RuntimeError as e:
    print(e)
    # "Generated code failed `ruff check`:"
    # "generated_component.py:3:8: F401 `os` imported but unused"
```

### How Ruff Is Located

The function searches for the `ruff` executable in this order:

1. Alongside the current Python interpreter (the venv `bin/` directory).
2. On the system `PATH` via `shutil.which()`.

If ruff is not found, it raises `RuntimeError` with instructions to install it.

---

## One Class Per File Convention

Every Pydantic model class that participates in a workflow lives in its own file. The file is named after the class.

```
workflows/
  evaluation_criteria/
    __init__.py
    flows.py
    EvaluationCriteria.py       # class EvaluationCriteria(...)
    Criterion.py                # class Criterion(...)
```

This convention makes the codebase easy to navigate. If you are looking for the `Criterion` model, you open `Criterion.py`. If you are looking for the `WorkflowSpec` model, you open `WorkflowSpec.py`.

It also keeps each file small and focused. A model file typically contains:

- The Pydantic model class with fields, validators, and docstrings.
- Workflow classmethods (`generate_from_chat`) that produce instances of that model.
- Any helper functions that are specific to that model.

### Example

```python
# workflows/workflow/WorkflowSpec.py
from __future__ import annotations
from typing import Annotated, ClassVar
from pydantic import BaseModel, Field, model_validator
from chat_workflow.annotations import Blob, Validation
from chat_workflow import BlobSyncMixin, LLMValidated
from chat_workflow import atomic_workflow_step


class WorkflowSpec(BlobSyncMixin, LLMValidated):
    """Complete workflow specification with diagram."""

    name: str = Field(..., description="Workflow name ending in 'Workflow'")

    diagram: Annotated[
        str,
        Blob(".mmd"),
        Validation("Must have at least 3 participants"),
    ] = Field(..., description="Mermaid sequenceDiagram")

    _validation_rules: ClassVar[list[str]] = [
        "All component names must be descriptive of their function",
    ]

    @model_validator(mode="after")
    def validate_diagram_structure(self):
        if self.diagram and "participant" not in self.diagram:
            raise ValueError("Diagram must declare participants")
        return self

    @atomic_workflow_step
    @classmethod
    def generate_from_chat(cls, context: str, session=None):
        """Generate a WorkflowSpec from a process description."""
        ...
```

### Package Structure With One Class Per File

```
workflows/workflow/
  __init__.py              # exports workflow steps for CLI discovery
  WorkflowSpec.py               # class WorkflowSpec(...)
  Component.py             # class Component(...)
  ComponentSpec.py  # class ComponentSpec(...)
  WorkflowInterface.py     # class WorkflowInterface(...)
  Resource.py              # class Resource(...)
  Deliverable.py            # class Deliverable(...)
  flows.py                 # composite/workflow step orchestration functions
```

The `__init__.py` re-exports the workflow steps for CLI discovery:

```python
# workflows/workflow/__init__.py
from workflows.workflow.flows import create_workflow
```

---

## Code Generation Helpers

The `chat_workflow/code_generator/` module provides several helpers for the generation pipeline. These are convenience functions used by the `Component.create()` flow and are available for any code generation task.

### generate_code()

Two calling conventions:

```python
from chat_workflow.code_generator import generate_code

# Pass through an existing source string (normalizes via libcst)
code = generate_code(source="class Foo:\n    pass\n")

# Generate a model class from field definitions
code = generate_code(
    class_name="Task",
    fields=[
        ("title", "str"),
        ("done", "bool"),
        ("priority", "int"),
    ],
)
```

When called with `source`, the string is parsed by libcst and re-emitted, normalizing whitespace and indentation. When called with `class_name` and `fields`, it builds a class definition with annotated assignments.

Note: the fields-only form creates a bare class with no methods, no imports, and no Pydantic `Field()` calls. It is a minimal starting point. Most real usage goes through the LLM-based approach instead.

### generate_field()

Generates a Pydantic field definition string:

```python
from chat_workflow.code_generator import generate_field

# With description
field_str = generate_field("name", "str", "User display name")
# Returns: 'name: str = Field(..., description="User display name")'

# Without description
field_str = generate_field("count", "int")
# Returns: 'count: int = Field(...)'
```

Useful when building field definitions programmatically before passing them to the LLM or to `generate_code()`.

### generate_workflow_method()

Generates the boilerplate for an `@atomic_workflow_step` classmethod:

```python
from chat_workflow.code_generator import generate_workflow_method

method = generate_workflow_method("Task")
print(method)
```

Output:

```python
@atomic_workflow_step
@classmethod
def generate_from_chat(
    cls,
    context: str,
    session = None,
):
    """Workflow method for Task."""
    ...
```

The method body is a placeholder (`...`). The LLM fills in the actual implementation when it generates the component.

### generate_model_validator()

Generates a `@model_validator` method with a simple truthiness check:

```python
from chat_workflow.code_generator import generate_model_validator

validator = generate_model_validator("name must be non-empty")
print(validator)
```

Output:

```python
from chat_workflow import ValidationError

@model_validator(mode="after")
def validate_business_rules(self):
    if not self.name:
        raise ValidationError("name must be non-empty")
    return self
```

If the field name differs from the first word of the rule, pass it explicitly:

```python
validator = generate_model_validator(
    "title must be non-empty",
    field_name="title",
)
```

### Complete Example: LLM + Helpers Pipeline

```python
from pathlib import Path

from chat_workflow.code_generator import verify_code

# Step 1: LLM emits raw Python code (simulated here)
llm_output = '''from __future__ import annotations
from pydantic import BaseModel, Field

from chat_workflow import atomic_workflow_step


class Task(BaseModel):
    title: str = Field(..., description="Task title")
    done: bool = Field(default=False, description="Completion status")

    @atomic_workflow_step
    @classmethod
    def generate_from_chat(
        cls,
        context: str,
        session = None,
    ):
        """Generate a Task from chat conversation."""
        ...
'''

# Step 2: Format and verify (raises on a lint violation)
cleaned_code = verify_code(llm_output)

# Step 3: Write to disk
output_path = Path("workflows/tasks/Task.py")
output_path.write_text(cleaned_code)
```

---

## Reference

| Function | File | Purpose |
|----------|------|---------|
| `verify_code(code, max_attempts)` | `chat_workflow/code_generator/` | Main pipeline: ruff format + lint, auto-fix, raise on failure |
| `generate_code(source=...)` | `chat_workflow/code_generator/` | Pass-through with libcst normalization |
| `generate_code(class_name=..., fields=...)` | `chat_workflow/code_generator/` | Generate bare model class from field tuples |
| `generate_field(name, type_, description)` | `chat_workflow/code_generator/` | Generate Pydantic field definition string |
| `generate_workflow_method(class_name)` | `chat_workflow/code_generator/` | Generate `@atomic_workflow_step` / `@classmethod` boilerplate |
| `generate_model_validator(rule, field_name)` | `chat_workflow/code_generator/` | Generate `@model_validator` with truthiness check |
| `import_module(path)` | `chat_workflow/code_generator/` | Dynamic module import |
| `reload_module(path)` | `chat_workflow/code_generator/` | Reload already-imported module |

For the design decisions behind LLM-generated code, see the [Workflow Author Guide](workflow-author-guide.md).