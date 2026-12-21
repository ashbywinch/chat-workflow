# Workflow Author Guide

This guide explains how to build workflows using the chat-workflow library. It covers the decorator API, Pydantic model patterns, and conversation orchestration.

## Decorator API: `@atomic_workflow_step` vs `@composite_workflow_step`

The library provides two decorators for authoring workflow steps:

### `@atomic_workflow_step` - Auto-orchestrated leaf functions

Use `@atomic_workflow_step` on functions that directly interact with the LLM. The docstring is the conversation prompt and the decorator handles everything: it reads the signature for parameters and the return annotation for the result model, runs the conversation, and returns the validated object. The body is a single `...` (Ellipsis) — never `pass`. The ellipsis is the honest placeholder for a declaration whose implementation is the prompt, and the type checker accepts it as the declared-return body while rejecting `pass`.

```python
from chat_workflow import atomic_workflow_step

@atomic_workflow_step
def generate_essay_from_topic(
    topic: Topic
) -> Essay:
    """You are a helpful essay writing tutor. Facilitate the user in writing a great essay on the given topic. Help them develop their essay writing skills as they go."""
    ...
```

**How it works:**
1. Uses the docstring as the step's procedure, after the session's overall conversation instructions
2. Prepends the session's existing conversation as history and appends only the new user and assistant turns
3. Runs a multi-turn conversation, including validating the object returned by the LLM and retrying if it's invalid
4. Provides the parameters and details of the expected return type (including validation) to the LLM under the hood
5. Returns the object that the LLM provides, or raises an exception if the LLM was unable to create a valid object.

**Required parameters:** `session` is supplied by the caller as a keyword (`session=session`); the decorator consumes it. An atomic step does not need to declare it in the signature. A composite step does declare it, because its body runs and passes it to child steps.

`chat_on_retry=True` (default off) lets a chat-on step repair a result its own rules reject: it fixes the result and resubmits, or returns `continue` with the one question that gets the missing fact. The validator's reasons are in the rejection turn; the schema carries the two responses. Without it, a rejected result ends the run.

### `@composite_workflow_step` - Composite functions

Use `@composite_workflow_step` on functions that compose multiple `@atomic_workflow_step` steps. It injects a `Session` object so the function can pass `session=session` to child functions.

```python
from chat_workflow import atomic_workflow_step, composite_workflow_step, Session

@atomic_workflow_step
def generate_topic(session: Session) -> Topic:
    """You are a helpful careers advisor. Help the user (a student) think up a good essay topic for an essay that will be part of their application for a course of some kind. You'll need to ask the user questions to determine what course they're applying for and what background they have that might feed into the essay topic"""

@composite_workflow_step
def generate_essay(
    session: Session,
) -> Essay:
    topic = generate_topic(session=session)
    return generate_essay_from_topic(topic, session=session)
```

**CLI auto-discovery**: Functions decorated with `@composite_workflow_step` and exported from the module are automatically discovered by the CLI. Their parameters (excluding `session`, `io`, `state`, `debug`) become CLI options. The function name is converted to kebab-case for the command name (e.g., `generate_essay` → `generate-essay`).

### Minimal component

A component is a Pydantic model and one chat-on classmethod. The model is the
artifact; the classmethod is the conversation that fills it. The framework
supplies the prompt, confirmation and validation, so the method body is `...`.

```python
from typing import ClassVar

from pydantic import Field

from chat_workflow import LLMValidated, atomic_workflow_step


class MinutesDraft(LLMValidated):
    """Structured meeting minutes."""

    meeting_date: str = Field(
        ..., min_length=1, description="When the meeting took place"
    )
    decisions: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)

    _validation_rules: ClassVar[list[str]] = [
        "Each decision states what was decided and why",
    ]

    @atomic_workflow_step
    @classmethod
    def create(cls, meeting_notes: str, attendee_list: str) -> MinutesDraft:
        ...
```

Call it with the materials and the session:

```python
draft = MinutesDraft.create(
    meeting_notes=notes,
    attendee_list=attendees,
    session=session,
)
```

The signature is the component's business input; `session` is supplied by the
caller and consumed by the decorator, so the method does not declare it. Use
field constraints (`min_length`, `ge`, `le`) for rules a machine can check and
`_validation_rules` for the qualitative ones.

## The session and the prompt

A step owns its own conversation. `Session.run` runs the top-level step — the
CLI and the eval harness do this explicitly — under the session's budget. It
does not set overall instructions, greet, or sign off. A nested step runs inside
the session, and each step sees only its own turns; the session transcript is
the log, not the step's prompt.

Put each thing where it belongs:

| Thing | Where it lives |
|---|---|
| This step's procedure — what to ask, in what order, when to stop | Your step docstring |
| The object's quality — fields, constraints, `_validation_rules` | The Pydantic model |
| The conversation checklist — what a good conversation looks like | `conversation_validation_rules` on the step, a list of `ConversationCriterion` |
| The response protocol — intent, message, result | `AgentResponse` and the `answer` tool; never a prompt |

Your docstring is the procedure, not the protocol and not the checklist. It does
not restate a checklist rule, and it never says "return JSON", "put the text in
`message`", or "never reply with plain text". The checklist is rendered into the
prompt as `## Conversation checklist` and is the same list the judge applies;
write falsifiable behaviours, not a paraphrase of the docstring. It states the
standard, not instructions: how to meet it is the docstring's job.

`Session.state.messages` is the session's log. A step's history is its own
turns; its prompt is not history. To run a meeting inside a conversation, spawn
a child and run its step:

```python
child = session.spawn(title="Kick-off meeting")
result = session.run(run_meeting)
```

The child starts with clean context; pass the brief as parameters to its step.
The session tree is the whole the user saw.

## Pydantic Model Patterns

### Good prompts

Prompt structure shapes model behavior as much as the words themselves. The model learns patterns from your prompt structure via in-context learning: numbered lists train it to continue counting, bullet points train it to keep listing, parallel sentence structures train it to copy the pattern. Budget models are especially susceptible.

**Prefer flowing natural language over structured lists.** A prompt like:

```
- When the user describes an output, summarize what they've said
- Use your domain expertise to fill in the details
- Ask one question at a time
```

...trains the model to produce bulleted lists in response. The same guidance as flowing prose:

```
When the user describes an output, summarize what they've said and use your domain expertise to fill in the details. Ask one question at a time.
```

...doesn't teach the model to copy a repetitive structure.

**Include explicit anti-repetition instructions.** Simple, direct language like "Do not re-ask or re-confirm what was already settled" is more effective than elaborate guidelines about "avoid repeating questions."

**Give one concrete example of the conversational rhythm.** A single dialogue example like "From what you've described, I'm seeing..." teaches the model the desired pattern better than five abstract rules.

**The prompt is the product.** When an eval fails, assume the prompt can be improved before blaming the model. The whole purpose of this library is to build agents that work with small, fast, cheap models.

### Business Rules in Models, Not Prompts

Business rules live in your Pydantic models, from where they are automatically added to the system prompt when you write a @atomic_workflow_step function that returns a model. You shouldn't need to add business rules to prompts that you write.

### Communicate Rules in JSON Schema

You can add `model_validators` to your Pydantic model. These will be used to verify what the LLM returns, but they aren't enough get the rules automatically added to your prompts. If the LLM repeatedly fails to satisfy your business rule, the rule is not visible enough in the model. Here's how to fix the model:

#### Best option if you can: Pydantic field constraints.

- Use Pydantic field constraints (`min_length` → `minItems`, `ge`/`le` → `minimum`/`maximum`). These are visible in your prompt and will be verified automatically when the LLM returns an object.

#### Second best option: Docstrings and descriptions
- Use `Field(description=...)` with plain-English conditional rules (e.g. `'Required when intent is SUCCESS. Must be null when intent is CONTINUE.'`). 
- Use class docstrings for class-level validation. These will appear in the JSON schema. 
- Write a `model_validator` that validates the same rules programmatically. Your validator will be called when the LLM returns an object.

You can test schemas with `Model.model_json_schema()` to verify that your rules are all visible in the output.

### SOLID/DRY Principles for Workflow Authors

These principles help you design maintainable, composable workflows.

#### Workflow Classes Are Rich Classes

Pydantic models can carry convenience methods. This is Pythonic and idiomatic. A model that validates data can also provide methods that operate on that data.

```python
from pydantic import BaseModel


class Criterion(BaseModel):
    """A single evaluation criterion with weight."""

    name: str
    description: str
    weight: float = 1.0


class EvaluationCriteria(BaseModel):
    """Collection of evaluation criteria."""

    criteria: list[Criterion] = []

    def add_criterion(self, name: str, description: str, weight: float = 1.0) -> None:
        self.criteria.append(Criterion(name=name, description=description, weight=weight))

    def total_weight(self) -> float:
        return sum(c.weight for c in self.criteria)

    def normalized_weights(self) -> list[float]:
        total = self.total_weight()
        return [c.weight / total for c in self.criteria]
```

Don't extract every method into a service class just for purity. A thin convenience method on the model itself is often clearer than a separate builder class.

#### Business Rules Live in Models, Not Prompts

Business rules go in Pydantic `model_validator` methods and field constraints. Prompts give behavioral guidance only. This separation means:

- Rules are enforced programmatically, not by hoping the LLM follows instructions
- Rules appear in the JSON schema PydanticAI sends on the `answer` tool
- Rules are testable with unit tests (no API key needed)
- Prompts stay focused on conversation strategy

#### Keep Prompts Focused on Behavioral Guidance

A prompt should tell the LLM how to behave, not what data format to produce. The framework handles schema formatting. Your prompt should cover:

- The role the LLM should adopt
- Conversation strategy and approach
- How to interact with the user
- What to do when information is incomplete

#### Compose Workflows from Small, Single-Purpose Functions

Each `@atomic_workflow_step` function should do one thing well. Compose them with `@composite_workflow_step` functions.

```python
from chat_workflow import atomic_workflow_step, composite_workflow_step, Session


@atomic_workflow_step
def gather_requirements(session: Session) -> Requirements:
    """Help the user articulate their requirements through guided questions."""
    ...

@atomic_workflow_step
def generate_specification(
    requirements: Requirements, session: Session
) -> Specification:
    """Transform requirements into a structured specification."""
    ...

@composite_workflow_step
def build_specification(
    topic: str = "", session: Session
) -> Specification:
    reqs = gather_requirements(session=session)
    return generate_specification(reqs, session=session)
```

This makes each step testable in isolation and reusable across workflows.

### Example Model

This example is from the internals of chat-workflow - it's the model that all LLM responses get wrapped in to support multi turn chat functionality.

```python
from pydantic import BaseModel, Field, model_validator
from typing import Generic, TypeVar
from chat_workflow import AgentIntent

TResult = TypeVar("TResult")

class AgentResponse(BaseModel, Generic[TResult]):
    intent: AgentIntent
    message: str | None = Field(
        default=None,
        description='Message for the user. Required when intent is CONTINUE. Must be null when intent is SUCCESS.',
    )
    result: TResult | None = Field(
        default=None,
        description='The result object. Required when intent is SUCCESS. Must be null when intent is CONTINUE.',
    )

    @model_validator(mode="after")
    def validate_intent_consistency(self):
        if self.intent == AgentIntent.CONTINUE:
            if not self.message:
                raise ValueError(
                    "CONTINUE intent requires a message field with your question for the user. "
                    "Do not include a result field."
                )
            if self.result is not None:
                raise ValueError(
                    "CONTINUE intent cannot include result. "
                    "Use intent=AgentIntent.SUCCESS if you have complete result to return."
                )
        elif self.intent == AgentIntent.SUCCESS:
            if self.result is None:
                raise ValueError(
                    "SUCCESS intent requires a result field with the complete result."
                )
        return self
```

## Parameter Descriptions via `Annotated`

Use `typing.Annotated[T, "description"]` to add descriptions that appear in the auto-generated `## Inputs` section of your prompt:

```python
from typing import Annotated

from chat_workflow import atomic_workflow_step


@atomic_workflow_step
def my_workflow_step(
    context: Annotated[
        str, "The topic or domain for which to generate data"
    ] = "",
) -> MyModel:
    ...
```

## The Session Turn Budget

A step does not declare a turn limit. The session owns one runaway guard: every
model turn in the session tree takes from the same counter, and the run stops
with `TurnLimitExceededError` only when that counter is exhausted. The
framework default is generous enough for a normal conversation; a step cannot
shorten it.

The caller can replace the guard when it hosts the session:

```python
from chat_workflow import Session, SessionLog, TurnBudget

result = my_workflow_step(
    context="example",
    session=Session(
        io=MyIO(),
        state=SessionLog(),
        budget=TurnBudget(40),
    ),
)
```

## Generic Refinement with TypeVar

Use `TypeVar` to create generic chat functions that work with any Pydantic model type:

```python
from typing import Annotated, TypeVar

from pydantic import BaseModel

from chat_workflow import atomic_workflow_step

ModelType = TypeVar("ModelType", bound=BaseModel)

@atomic_workflow_step
def refine(
    initial_object: Annotated[ModelType, "The object to review"],
) -> ModelType:
    """System prompt for refinement..."""
    ...
```

The `@atomic_workflow_step` decorator resolves the `TypeVar` to the concrete type passed as `initial_object` at runtime.

## UserIO Base Class

All `@atomic_workflow_step` functions require an I/O adapter subclassing `UserIO`:

```python
class UserIO:
    def display(self, message: str) -> None: ...  # Show a turn
    def prompt(self, label: str) -> str: ...      # Read input
    def confirm(self) -> Confirmation: ...        # Read the typed yes/no
```

The CLI provides `TyperUserIO` (using `typer.echo`/`typer.prompt`). For tests, use `unittest.mock.Mock()`.

### Custom I/O Implementation

```python
from chat_workflow import Confirmation, No, Session, SessionLog, UserIO, Yes

class MyIO(UserIO):
    def display(self, message: str) -> None:
        print(f"Assistant: {message}")
    
    def prompt(self, label: str) -> str:
        return input(f"{label}: ")

    def confirm(self) -> Confirmation:
        return Yes() if input("Accept? [y/N] ").lower().startswith("y") else No(
            reason=input("Why not? ")
        )

# Use in workflow
result = my_workflow_step(
    context="example",
    session=Session(io=MyIO(), state=SessionLog()),
)
```

## Complete Example

Here's a complete example showing all patterns together:

```python
from typing import Annotated, TypeVar
from pydantic import BaseModel, Field
from chat_workflow import atomic_workflow_step, composite_workflow_step, Session

# Define a simple model
class MyData(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=10)
    priority: int = Field(..., ge=1, le=5)

# Leaf atomic_workflow_step function
@atomic_workflow_step
def generate_data(
    topic: Annotated[str, "Topic for data generation"] = "",
) -> MyData:
    """Help the user create structured data about {topic}.
    
    Guide them through defining title, description, and priority.
    Use clarifying questions to ensure quality data."""
    ...

# Generic refinement function
ModelType = TypeVar("ModelType", bound=BaseModel)

@atomic_workflow_step
def refine_data(
    initial_data: Annotated[ModelType, "Data to refine"],
) -> ModelType:
    """Review and improve the provided object.
    
    Ask questions to help the user enhance clarity, completeness, and quality."""
    ...

# Composite workflow step
@composite_workflow_step
def generate_reviewed_data(
    topic: str = "",
    session: Session,
) -> MyData:
    # Generate initial data
    data = generate_data(topic=topic, session=session)
    
    # Refine it
    refined_data = refine_data(initial_data=data, session=session)
    
    return refined_data
```

For debugging LLM interactions, see the [Contributor Guide](../contributors/contributor-guide.md#debugging-llm-interactions).

## Next Steps

- See [../users/example-evaluation-criteria.md](../users/example-evaluation-criteria.md) for a complete worked example using these patterns to build an evaluation criteria workflow.
- See [code-generation.md](code-generation.md) for LLM-based workflow code generation and the format-then-check verification.

## Annotations & Mixins

The library provides two annotations (`Blob`, `Validation`) for tagging model fields with metadata, and two mixins (`BlobSyncMixin`, `LLMValidated`) that act on those annotations to provide file materialization and natural-language validation.

Both mixins are independent: you can use one, both, or neither in any model.

### Blob Annotation

The `Blob` annotation marks a field's content for materialization to a file on disk. Use it with `typing.Annotated` on string fields.

```python
from typing import Annotated
from pydantic import BaseModel
from chat_workflow.annotations import Blob

class DiagramModel(BaseModel):
    title: str
    diagram_code: Annotated[str, Blob(".mmd")] = ""
```

When combined with `BlobSyncMixin`, the field value is written to `{output_dir}/{field_name}{extension}`.

The `Blob` annotation constructor accepts a single `extension` parameter (default `".txt"`) that controls the file suffix.

### Validation Annotation

The `Validation` annotation attaches a natural-language validation rule to a field. The rule is expressed as a plain string.

```python
from typing import Annotated
from pydantic import BaseModel
from chat_workflow.annotations import Validation

class TeamPlan(BaseModel):
    members: Annotated[str, Validation("Must list at least 3 members")]
    timeline: Annotated[str, Validation("Must include specific dates or milestones")]
```

When combined with `LLMValidated`, all rules are verified by an LLM call during model validation. Rules are also automatically injected into the field's JSON schema description.

### BlobSyncMixin

`BlobSyncMixin` automatically materializes `Blob`-annotated fields to files on disk. Add it to your Pydantic model alongside `Blob` annotations.

```python
from pathlib import Path
from typing import Annotated
from pydantic import BaseModel
from chat_workflow.annotations import Blob
from chat_workflow import BlobSyncMixin

class ArchitectureModel(BlobSyncMixin):
    title: str
    diagram: Annotated[str, Blob(".mmd")] = ""
    config: Annotated[str, Blob(".yaml")] = ""

# Usage
model = ArchitectureModel(title="My App", diagram="graph TD...", config="key: value")
model.materialize_blobs(Path("/tmp/output"))

# Get paths for individual fields
diagram_path = model.get_blob_path("diagram")
config_path = model.get_blob_path("config")
```

The mixin provides:

- `materialize_blobs(output_dir: Path) -> BlobSyncMixin` -- writes all `Blob` fields to `{output_dir}/{field_name}{extension}`. Creates `output_dir` if needed. Returns `self` for chaining.
- `get_blob_path(field: str) -> Path | None` -- returns the filesystem path where a field was materialized, or `None` if not yet materialized.

Under the hood, `get_blob_fields()` inspects `model_fields` metadata for `Blob` instances.

### LLMValidated

`LLMValidated` validates natural-language rules against model data using an LLM call. Add it to your model alongside `Validation` annotations.

```python
from typing import Annotated, ClassVar
from pydantic import BaseModel
from chat_workflow.annotations import Validation
from chat_workflow import LLMValidated

class ProjectPlan(LLMValidated):
    _validation_rules: ClassVar[list[str]] = [
        "The overall plan must be achievable within the stated timeline",
    ]

    goals: Annotated[str, Validation("Must have at least 2 specific goals")]
    timeline: Annotated[str, Validation("Timeline must be realistic and include milestones")]

plan = ProjectPlan(
    goals="Launch MVP, Acquire 100 users",
    timeline="Q1 2026: MVP launch, Q2 2026: 100 users",
)
# validate_llm_rules runs automatically via @model_validator(mode="after")
```

How it works:

1. **Per-field rules**: `Validation("...")` annotations on individual fields are collected by `collect_per_field_rules()`.
2. **Model-level rules**: Add model-wide rules via the `_validation_rules: ClassVar[list[str]]` class variable.
3. **Schema injection**: `__pydantic_init_subclass__` automatically appends each field's `Validation` rules as bullet points in the field's `description`, making them visible in JSON schemas and LLM prompts.
4. **LLM verification**: `validate_llm_rules` (a `@model_validator(mode="after")`) collects all rules, builds a prompt with the current instance data, and calls the LLM. If any rule is violated, a `ValidationError` is raised.
5. **Graceful failure**: If no API key is configured, validation is silently skipped. This allows model construction in tests and development without an API connection.

### Using Both Mixins Together

The mixins work independently and can be combined in the same model:

```python
from pathlib import Path
from typing import Annotated, ClassVar
from pydantic import BaseModel
from chat_workflow.annotations import Blob, Validation
from chat_workflow import BlobSyncMixin, LLMValidated

class Specification(BlobSyncMixin, LLMValidated):
    _validation_rules: ClassVar[list[str]] = [
        "The specification must be internally consistent",
    ]

    title: str
    content: Annotated[str, Blob(".md"), Validation("Must be at least 100 words")]

spec = Specification(title="API Design", content="...")
spec.materialize_blobs(Path("./docs"))
```

`BlobSyncMixin` handles file materialization; `LLMValidated` handles rule enforcement. Each operates on its own annotation type without interference.

## Workflow Patterns

Real workflows combine the decorators, models, and refinement patterns into reusable structures. This section documents the three most common patterns found in the codebase.

### Three-Layer Architecture

The framework uses a three-layer architecture for building components, each with distinct responsibilities:

1. **WorkflowSpec** (architect) — `WorkflowSpec.create()` runs one interface conversation (`WorkflowInterface.design_from_chat()`) that defines the components and the steps each performs. It produces a `ComponentSpec` contract for each one, and the composite assembles the spec deterministically. The architecture is considered final before Component starts.

2. **Component** (designer) — `Component.create()` takes the architecture from WorkflowSpec and designs component internals through a multi-phase conversation with the user. It produces a complete design spec.

3. **ComponentSourceCode** (executor) — `ComponentSourceCode.generate()` takes a complete design spec and translates it into Python code statelessly. No design decisions remain at this layer. No user conversation about code.

The design flows through four phases inside `Component.create()`:

- **Phase 1: User Context** (`ComponentInteractionContext.generate_from_chat()`) — Gathers the user's priorities, where the assistant should offer its expertise, the tone they want, and their pain points. Returns a `ComponentInteractionContext`; it is input to the design that follows.
- **Phase 2: Domain Exploration** (`ComponentDomainSpec.generate_from_chat()`) — Understands what the artifact IS and what makes it good in the user's domain, shaped by that context. A domain-knowledge quality criterion is proposed as one hypothesis and included only when the user agrees. Returns a `ComponentDomainSpec`.
- **Phase 3: Structural Design** (`ComponentStructure.generate_from_chat()`) — Chat-off. Translates domain concepts into Pydantic field definitions and `@model_validator` rules, using the context where it names a preference. A record inside a field — an action item with an owner and a due date — is declared in `nested_models` and referenced by name in the field's `type_expr`; it is not left as `list[dict]`. Returns the structure without a user turn.
- **Phase 4: Code Generation** (`ComponentSourceCode.generate()`) — Statelessly translates the complete design spec into Python code. No user conversation about code. The model writes the module with bound file editor tools (`create_file`, `view_file`, `replace_in_file`, `insert_in_file`, `undo_edit`), ends its turn when the file is correct, and the framework validates the file on disk. The generated `_validation_rules` contain the non-deterministic `what_good_looks_like` entries verbatim, while deterministic criteria are evaluated by field constraints or validators; new criteria are agreed in Phase 2, not added here.

Each phase has its own return type with its own validation rules. This keeps the cognitive load on the LLM manageable per step and makes each phase independently testable.

See the [contributor guide](../contributors/contributor-guide.md#architecture-principles) for the full architecture principles (domain boundaries, loose coupling, user-domain conversations, quality-as-validation, and Pydantic as gatekeeper).

### WorkflowSpec.create()

A `@composite_workflow_step` classmethod that orchestrates multiple `@atomic_workflow_step` steps end to end. This is the top-level entry point users call from the CLI.

The canonical example is `WorkflowSpec.create()` in `workflows/workflow/workflow_spec/workflowspec.py`. It chains several steps together:

1. Generate a process analysis from a user's plain-English description
2. Analyze outputs, then inputs
3. Design the interface in one conversation: the components and the steps each performs
4. Assemble the spec deterministically and render the diagram from the records
5. Create each identified component from its contract

```python
from chat_workflow import Session, composite_workflow_step

@composite_workflow_step
@classmethod
def create(
    cls,
    process_description: str = "",
    *,
    session: Session,
    existing_components: list[str] | None = None,
) -> WorkflowSpec:
    """Create a complete workflow artifact through conversation."""

    # Step 1: Understand the process
    analysis = ProcessDefinition.generate_from_chat(
        process_description=process_description, session=session
    )

    # Step 2: What the user makes, and the material they already have
    outputs = Deliverable.generate_from_chat(analysis=analysis, session=session)
    inputs = Resource.generate_from_chat(deliverables=outputs, session=session)

    # Step 3: One conversation designs the interface
    interface = WorkflowInterface.design_from_chat(
        analysis=analysis,
        inputs=inputs,
        outputs=outputs,
        existing_components=existing_components or [],
        session=session,
    )

    # Step 4: The composite assembles; the diagram is a projection, not a step
    workflow = cls.assemble(
        analysis=analysis,
        components=interface.components,
        inputs=inputs,
        outputs=outputs,
    )

    # Step 5: Create each component from its contract
    for req in workflow.components:
        ComponentModel.create(
            requirements=req,
            analysis=analysis,
            inputs=inputs,
            outputs=outputs,
            session=session,
        )

    return workflow
```

The interface step is the one place the workflow's design is created. It returns a `WorkflowInterface` — the components, each with its steps — not the whole spec. `WorkflowSpec.assemble()` copies the records it was given and renders the diagram from them. The composite has no prompt, no confirmation and no validation: the interface step's own confirmation is the approval, and `WorkflowSpec`'s rules judge the assembled design.

**When to use this pattern:** When you have a multi-step process where each step is a separate `@atomic_workflow_step` call and the steps must run in sequence. The `@composite_workflow_step` decorator injects a shared `Session` so each step gets the same I/O and state. The result is a single CLI command that hides all internal orchestration.

### Component.create()

A `@composite_workflow_step` classmethod that creates a single self-contained artifact through a multi-phase design process. It orchestrates four phases: domain exploration, structural design, interaction preferences, and code generation.

The canonical example is `Component.create()` in `workflows/workflow/component.py`. It takes a `ComponentSpec` plus the workflow's `analysis`, `inputs` and `outputs`, and produces a `Component` with a `code_path` pointing to a written file.

`ComponentSpec` is the contract the workflow owns: the artifact's name, purpose, scope, owner, material names copied exactly from the workflow inputs (`name`, never the role in `source`), the document or metric, and the process steps the component performs. A component is a domain noun — one artifact kind the person names, keeps, and can point at — not a nouned verb or agent noun such as "Emailer", "Sender", or "Manager". A step is a verb — something done to that artifact. Emailing, sending, reviewing, approving, publishing, filing, or updating an artifact is a step of the component that owns it, not a new component. The component never changes its contract; it may report that the contract is impossible. Each required input becomes one parameter on the generated `create` method.

```python
from pathlib import Path
from pydantic import BaseModel
from chat_workflow import Session, composite_workflow_step

class Component(BaseModel):
    """A single created business component on disk."""
    name: str
    purpose: str
    code_path: Path
    model_class: str

    @composite_workflow_step
    @classmethod
    def create(
        cls,
        requirements: ComponentSpec,
        analysis: ProcessDefinition,
        inputs: list[Resource],
        outputs: list[Deliverable],
        *,
        session: Session,
        output_dir: Path | None = None,
    ) -> Component:
        """Create and materialize one component from requirements."""

        # Phase 1: Gather the user's context
        interaction_context = ComponentInteractionContext.generate_from_chat(
            requirements=requirements,
            analysis=analysis,
            outputs=outputs,
            session=session,
        )

        # Phase 2: Understand the domain concept
        domain_spec = ComponentDomainSpec.generate_from_chat(
            responsibilities=requirements,
            analysis=analysis,
            inputs=inputs,
            outputs=outputs,
            interaction_context=interaction_context,
            session=session,
        )

        # Phase 3: Design the Pydantic structure
        structure = ComponentStructure.generate_from_chat(
            domain_spec=domain_spec,
            interaction_context=interaction_context,
            session=session,
        )

        # Phase 4: Generate the code (stateless, no user chat)
        design_spec = ComponentDesignSpec(
            domain_spec=domain_spec,
            structure=structure,
            interaction_context=interaction_context,
            required_inputs=list(requirements.required_inputs),
        )
        generated = ComponentSourceCode.generate(
            design_spec=design_spec,
            session=session,
        )

        # The model's deterministic validation already formatted the code and
        # held it to `ruff check`; write the validated result.
        clean_code = generated.code
        if output_dir is None:
            output_dir = Path.cwd() / "workflows" / requirements.name.lower()
        output_dir.mkdir(parents=True, exist_ok=True)
        code_path = output_dir / f"{requirements.name.lower()}.py"
        code_path.write_text(clean_code)

        return cls(
            name=requirements.name,
            purpose=structure.description,
            code_path=code_path,
            model_class=requirements.name,
        )
```

Each phase is a separate `@atomic_workflow_step` with its own return type and validation rules:

- **Phase 1** (`ComponentInteractionContext.generate_from_chat()`) — Conversational. Gathers the user's priorities, where the assistant should offer its expertise, the tone they want, and their pain points. Returns a `ComponentInteractionContext`.
- **Phase 2** (`ComponentDomainSpec.generate_from_chat()`) — Conversational. Probes what the artifact is, what makes it good, and what quality criteria matter, shaped by the context. A domain-knowledge quality criterion is proposed as one hypothesis and included only when the user agrees. Returns a `ComponentDomainSpec` with the domain understanding.
- **Phase 3** (`ComponentStructure.generate_from_chat()`) — Chat-off. Translates domain concepts into Pydantic field definitions and `@model_validator` rules, using the context where it names a preference. A record inside a field is declared in `nested_models` and referenced by name; it is not `list[dict]`. Returns the structure without a user turn.
- **Phase 4** (`ComponentSourceCode.generate()`) — Stateless. Takes the complete design spec and produces Python code. No user conversation about code. The generated `_validation_rules` contain the non-deterministic `what_good_looks_like` entries verbatim, while deterministic criteria are evaluated by field constraints or validators; new criteria are agreed in Phase 2.

The pattern separates the design conversations (Phases 1-2) and the chat-off generation steps (Phases 3-4), each an `@atomic_workflow_step`, from the procedural work (verification, file writing, object construction) that happens in the `@composite_workflow_step` wrapper. Each phase has its own return type with its own validation rules, keeping the cognitive load on the LLM manageable per step.

**When to use this pattern:** When each unit of work produces a file or other side effect on disk. The `@atomic_workflow_step` leaves handle the generative parts; the `@composite_workflow_step` parent handles orchestration, I/O, validation, and error recovery. This keeps each LLM step focused on one aspect of the design.

### The interface step and its confirmation

`WorkflowSpec.create()` no longer asks the model to re-emit the spec, and it has
no separate refine pass. `WorkflowInterface.design_from_chat()` is one chat-on
atomic step: it creates the components and their steps from the records, and
returns a Pydantic model whose render includes the diagram. The framework shows
that render and asks the user to accept it; a rejection is a turn in the same
conversation. The composite then assembles the spec deterministically.

The step is `chat_on_retry=True`: if its own rules reject the result, the model
either fixes it from the conversation or asks the one question that gets the
missing fact. The validator's reasons are in the rejection turn, the
schema carries the two responses, and the session budget bounds the loop. There
is no separate retry count.

A generic refinement loop still exists for workflows that review an object that
was already built — the evaluation-criteria example uses `refine()` — but
`WorkflowSpec` does not: the step that creates the interface owns its own
confirmation.

## Code Generation

See [code-generation.md](code-generation.md) for documentation of code generation patterns and LLM-based workflow generation.
