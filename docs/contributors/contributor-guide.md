# Contributor Guide

This guide is for developers working **on** the chat-workflow library itself. If you're looking to build workflows using the library, see the [workflow author guide](../workflow-authors/workflow-author-guide.md).

If you are new to the codebase, start with [../reference/domain-concepts.md](../reference/domain-concepts.md) — it defines the core vocabulary (workflow step, turn, session, etc.) and maps each term to equivalent concepts in the broader LLM ecosystem.

For coding standards, see [../coding-standards.md](../coding-standards.md).
For git workflow and PR guidance, see [git-workflow.md](git-workflow.md).

---

## What This Project Does

Chat Workflow is a Python library that enables LLM workflow authors to generate structured and validated data via multi-turn LLM conversations. Workflow authors compose chat steps and data definitions into arbitrarily complex workflows.

## Key Files

Sources live in a `src/` layout under `packages/`; paths below are relative to
the owning package's `src/` directory and the module names are unchanged by the
split.

| File | What |
|------|------|
| `chat_workflow/decorators/` | `@atomic_workflow_step`/`@composite_workflow_step` decorators |
| `chat_workflow/workflow_step.py` | `WorkflowStep` — drives a single workflow step turn loop |
| `chat_workflow/session.py` | `Session` — runtime context (IO, state, config) |
| `chat_workflow/session_log/` | `SessionLog` — accumulated session state, one file per record |
| `chat_workflow/debug.py` | `StreamingDebug` — real-time LLM tracing |
| `chat_workflow/conversation/` | `Conversation.send()` — multi-provider LLM client via PydanticAI |
| `chat_workflow/config.py` | Singleton `Config()` — reads `config.json` for provider/model/timeout |
| `chat_workflow/exceptions/` | Custom exception hierarchy, one file per class |
| `chat_workflow_cli/cli/` | CLI with automatic workflow discovery |
| `chat_workflow/session_logging/` | Session logging to disk |
| `chat_workflow/stepprompt.py` | Prompt formatting: `StepPrompt` with `types_section()`, `inputs_section()`, `docstring()` |
| `chat_workflow/signature.py` | Type introspection: `Signature` resolves hints and `Annotated` descriptions |
| `chat_workflow/__init__.py` | Public API exports |
| `chat_workflow/annotations/` | One file per annotation class (`Blob`, `Projection`, `Validation`, `UserLabel`, `UserLabels`) |
| `chat_workflow/mixins/` | BlobSyncMixin and LLMValidated mixins, one file per class |
| `workflows/workflow/component.py` | `Component` — orchestrator with 4-phase `create()` |
| `workflows/workflow/component_spec.py` | `ComponentSpec` — interface from WorkflowSpec to Component |
| `workflows/workflow/component_source_code/componentsourcecode.py` | `ComponentSourceCode` — stateless code executor |
| `workflows/workflow/component_domain_spec.py` | `ComponentDomainSpec` — Phase 2 output (domain understanding) |
| `workflows/workflow/component_structure.py` | `ComponentStructure` — Phase 3 output (Pydantic structure) |
| `workflows/workflow/component_interaction_context.py` | `ComponentInteractionContext` — Phase 1 output (the user's context) |
| `workflows/workflow/design_spec.py` | `ComponentDesignSpec` — the 3 design outputs plus the component's required inputs; input to Phase 4 |

Example workflows live in the `workflows/` directory.

## Architecture Overview

### Core Concepts

- **High usability for workflow authors**: Authors must be able to easily figure out the library and create extremely readable workflows with minimal boilerplate
- **Structured outputs via PydanticAI's answer tool**: LLM returns Pydantic objects
- **Multi-turn conversation**: Stateful orchestrator manages dialogue flow
- **Dual configuration**: Provider/model/preset in `config.json`, API keys and the gateway endpoint in the environment (`OPENAI_API_KEY`, `OPENAI_BASE_URL`)
- **Configuration at the edge**: Configuration must only be set/read at the perimeter (CLI, test setup, etc.)
- **Fail fast**: We are never backwards compatible. If something is configured incorrectly we fail fast instead of using defaults
- **User-friendly error messages**: All error messages shown to users or workflow authors should be clear and helpful

### Three-Layer Architecture

The framework uses a three-layer architecture for building components, each with distinct responsibilities:

1. **WorkflowSpec** (architect) — `WorkflowSpec.create()` runs one interface conversation (`WorkflowInterface.design_from_chat()`) that defines the components and the steps each performs. It produces a `ComponentSpec` contract for each one, and the composite assembles the spec deterministically. The architecture is considered final before Component starts.

2. **Component** (designer) — `Component.create()` takes the architecture from WorkflowSpec and designs component internals through a multi-phase conversation with the user. It produces a complete design spec.

3. **ComponentSourceCode** (executor) — `ComponentSourceCode.generate()` takes a complete design spec and translates it into Python code statelessly. No design decisions remain. No user conversation about code.

#### Multi-Phase Design

`Component.create()` orchestrates four phases, each a separate `@atomic_workflow_step` with its own return type and validation rules:

- **Phase 1: User Context** (`ComponentInteractionContext.generate_from_chat()`) — Gathers the user's priorities, where the assistant should offer its expertise, the tone they want, and their pain points. Returns a `ComponentInteractionContext`; it is input to the design that follows.
- **Phase 2: Domain Exploration** (`ComponentDomainSpec.generate_from_chat()`) — Understands what the artifact IS and what makes it good in the user's domain, shaped by that context. Returns a `ComponentDomainSpec`.
- **Phase 3: Structural Design** (`ComponentStructure.generate_from_chat()`) — Translates domain concepts into Pydantic field definitions and `@model_validator` rules, using the context where it names a preference. Returns a `ComponentStructure`.
- **Phase 4: Code Generation** (`ComponentSourceCode.generate()`) — Statelessly translates the complete design spec into Python code. Returns a `ComponentSourceCode`.

Each phase has its own return type with its own validation rules. This keeps the cognitive load on the LLM manageable per step and makes each phase independently testable.

#### Architecture Principles

The architecture follows these principles. Because we are building a **system that builds components**, every rule applies twice: our own components must follow them, AND the validation rules we write must ensure the components we generate also follow them.

1. **Every component has a clear domain purpose and boundary** — Named after an artifact (noun), not a process (verb). Boundary is explicit. Other components interact through its interface, not its internals.

2. **A good workflow has loosely coupled components with clear interfaces** — Minimize dependencies. Each component's interface (what it expects and produces) is explicit and stable. Changes to internals should not ripple to other components.

3. **All conversations with the user stay in the user's domain** — Workflow discusses the user's process, Component discusses the user's artifact. Never about Python, Pydantic, or code structure. Generated components' ``@atomic_workflow_step`` docstrings must frame the task around the user's domain.

4. **"What Good Looks Like" becomes validation rules** — Proactively ask the user what makes excellent output. Encode quality criteria as ``Field(constraints=...)`` and ``@model_validator`` rules, never as prompt text.

5. **Validation rules never go in prompts** — Business rules → ``Field(constraints=...)`` or ``@model_validator``. "Always ask who attended" → ``attendees: list[str] = Field(min_length=1)``. "Don't hallucinate" → framework-level, not per-component.

6. **Pydantic is the Gatekeeper** — Catch bad LLM output at construction time. Never write fallback logic, workarounds, or fuzzy matching to handle incorrect output. The correct response to bad LLM output is always: improve the prompt.

**Information flow** — ``WorkflowSpec.create()`` produces ``ComponentSpec`` (name, purpose, scope, inputs, type). ``Component.create()`` takes that spec plus the workflow's ``analysis``, ``inputs`` and ``outputs``, then runs multi-phase design: ``InteractionContext.generate_from_chat()`` → ``DomainSpec.generate_from_chat()`` → ``Structure.generate_from_chat()`` → ``ComponentSourceCode.generate()``. Each phase has its own return type and validation. The generated component is a Pydantic BaseModel with its own ``@atomic_workflow_step`` method for creating business artifacts.

### File Responsibilities

#### `chat_workflow/workflow_step.py` — Conversation Logic
- Core class: `WorkflowStep`
- Consumes the session-wide turn budget; it has no per-step limit of its own
- Receives system prompt from `@atomic_workflow_step` decorator
- Two outcomes: continue/success

#### `conversation/` — LLM Abstraction
- One model path for every provider via `Conversation.send()`
- Supports any OpenAI-compatible endpoint the gateway routes to
- Uses PydanticAI; the answer travels as a forced `answer` tool call

#### `chat_workflow_cli/cli/` — CLI with Auto-Discovery
- Discovers `@composite_workflow_step` functions in `workflows/` directory
- Converts function parameters to CLI options (excluding `session`, `io`, `state`, `debug`); every command also exposes `--max-turns` for the session budget
- Uses `__signature__` override with `typing.get_type_hints()` for type resolution
- Handles `from __future__ import annotations` string annotations

#### `config.py` — Configuration Management
- Singleton configuration manager
- Reads ONLY from `config.json`
- Provides: provider, model, temperature, `max_retries`, `api_base`, `api_key_env`
- Note: API keys and the gateway endpoint (`OPENAI_BASE_URL`) come from the environment, not config.json

## Development Commands

```bash
make                # Create venv, install deps + hooks, create .env from .env.example
make check          # Lint + typecheck — the gate CI and the pre-push hook run
make test          # Unit tests only (no API key needed, ~2s)
make test-verbose  # Same with verbose output per test
make evals          # Real-API evals through Cloudflare AI Gateway (~90s)
make evals-verbose  # Same with verbose output
make lint           # ruff check
make typecheck      # pyrefly — zero diagnostics allowed
make coverage       # Unit tests + coverage.xml
```

## Critical Patterns

- **Tests fail (not skip) without API keys** — this exposes missing infrastructure intentionally
- **Custom exceptions** for all error cases — CLI formats them, orchestrator raises them
- `AgentResponse` is a discriminated union of `Continue` and `Success`, each with its own intent
- `WorkflowStep.process_turn()` checks the session turn budget, calls LLM, handles intent
- The turn limit raises `TurnLimitExceededError`; a completed step with no result raises `WorkflowStepFailedError`

## Testing Strategy

See the full [testing documentation](testing.md) for details.

### Philosophy
1. **Fail fast with exceptions** — code raises, doesn't return failure objects
2. **Clear separation** — unit tests (mocked) vs evals (real API)
3. **Infrastructure exposure** — evals **fail (not skip)** when API keys missing
4. **Proper mocking** — test logic with mocks, test prompts with real API

### Test Structure
```
tests/
├── unit/
│   ├── test_models.py              # Pydantic model validation (no mock)
│   ├── test_orchestrator_logic.py  # Orchestrator logic (mock _call_llm)
│   └── test_conversation.py     # the model call (FunctionModel)
└── evals/
    └── test_real_api.py            # Real API tests (require config.json + API key)
```

### Test Coverage Goals
- **Models**: 100% (validation, business rules)
- **Orchestrator logic**: 100% (turn management, action handling)
- **LLM interaction**: 100% (retry logic, error handling)
- **Integration**: Critical paths only (real API interaction)

## Debugging LLM Interactions

When evals hang or behave unexpectedly, enable debug tracing with an environment variable:

```bash
CHAT_WORKFLOW_DEBUG=1 make evals
```

Or for a single test:
```bash
CHAT_WORKFLOW_DEBUG=1 .venv/bin/python -m unittest tests.evals.test_real_api.TestRealAPI.test_name -v
```

This streams all LLM requests/responses to stderr with timing:
```
[15:44:16.001] ━━━ LLM REQUEST ━━━
[15:44:16.001] Model: openrouter/google/gemini-2.0-flash-lite-001
[15:44:16.001] [0] system: You are a helpful assistant...
[15:44:16.001] Waiting for response...
[15:44:17.234] ━━━ LLM RESPONSE (1233ms) ━━━
```

## Common Tasks & Where to Look

| Task | Primary File | Key Function/Method |
|------|--------------|---------------------|
| Add business rule | Example workflow models | `model_validator` methods |
| Modify generic prompt | `chat_workflow/stepprompt.py` | `StepPrompt.docstring()`, `.types_section()`, `.inputs_section()` |
| Add/modify type introspection | `chat_workflow/signature.py` | `Signature.hint()`, `.description()`, `.unwrap()` |
| Add test for new feature | `tests/unit/` | Follow existing test patterns |
| Add eval for new feature | `tests/evals/` | Follow existing eval patterns |
| Modify conversation flow | `chat_workflow/workflow_step.py` | `WorkflowStep.process_turn()` |
| Add LLM provider | `chat_workflow/conversation/` | `Conversation.send()` |
| Modify CLI auto-discovery | `chat_workflow_cli/cli/` | `build_cli_app()`, `discover_workflow_functions()` |

### Quick Start for Common Changes

**Modify conversation flow:**
1. Edit `@atomic_workflow_step`-decorated function docstrings in example workflow files
2. Check `WorkflowStep.process_turn()` logic in `workflow_step.py`
3. Update `tests/unit/test_orchestrator_logic.py`

**Add LLM provider:**
1. Update `chat_workflow/conversation/` `Conversation.send()`
2. Add provider configuration handling

**Modify CLI auto-discovery:**
1. Check `chat_workflow_cli/cli/buildcliapp.py`'s `build_cli_app()` function
2. The `@composite_workflow_step` decorator sets `_is_workflow_step = True` on functions
3. CLI discovers these functions via `discover_workflow_functions()`
4. Function parameters (excluding `session`, `io`, `state`, `debug`) become CLI options
5. Function names are converted to kebab-case for command names

## Reference Docs

- [Domain Concepts](../reference/domain-concepts.md) — Vocabulary defined and mapped to the broader LLM ecosystem
- [Coding Standards](../coding-standards.md) — Types, principles, naming, smells
- [Git Workflow](git-workflow.md) — Branching, commits, PR descriptions
- [testing.md](testing.md) — Full testing strategy and patterns
