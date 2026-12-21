# TECHSPEC — chat-workflow

## Technology choices

| Choice | Why | Requirement |
|---|---|---|
| Python 3.12 | Current house runtime; typing and `match` support | R1–R7 |
| Pydantic v2 | Models are the contract: field descriptions feed the prompt, validators enforce business rules | R1, R3 |
| PydanticAI (`pydantic-ai-slim`) | One model path over an OpenAI-compatible gateway; the answer is a forced tool call, which the endpoint enforces | R5 |
| Typer | CLI discovery is a small surface with good help text | R2 |
| codegen / libcst | Workflow code generation and static verification | R2 |
| Cloudflare AI Gateway | Provider keys stay out of the app; OpenCode → DeepSeek failover; per-repo analytics | R5 |
| uv + ruff + pyrefly | Reproducible installs; lint and type gates that run in seconds | contributor workflow |

No spikes are open. The one deliberate deviation — `unittest` instead of
`pytest` — is recorded in [coding standards](coding-standards.md): the eval
harness needs module-level discovery and a timeout wrapper.

## Domain vocabulary

See [domain concepts](reference/domain-concepts.md) for the vocabulary and the
terms not to use.

## Architecture

```mermaid
flowchart TD
    CLI[chat_workflow_cli] -->|discovers and runs| WF[workflows/*]
    WF -->|composes| CORE[chat_workflow core]
    CORE -->|Conversation + PydanticAI| GW[Cloudflare AI Gateway]
    GW --> OPENCODE[OpenCode primary]
    GW --> DEEPSEEK[DeepSeek fallback]
    CORE --> MODELS[Pydantic models + validators]
    CORE --> BLOB[Blob materialisation]
```

### Layer boundaries (enforced)

`tests/unit/test_architecture.py` asserts, by scanning production imports:

- `packages/chat-workflow/src/chat_workflow/` (the core) may not import
  `workflows/` or `chat_workflow_cli/`.
- `packages/chat-workflow-components/src/workflows/` may import the core; it
  may not import the CLI.
- `packages/chat-workflow-cli/src/chat_workflow_cli/` is the composition root
  and may import both.

The architecture test encodes the layering as designed now; a deliberate
layering change updates the test in the same commit.

## Object model

Paths below are relative to the owning package's `src/` directory
(`packages/<package>/src/`); module names are unchanged by the package split.

| Concept | Owner | Contract |
|---|---|---|
| `Config` | `chat_workflow/config.py` | Reads `config.json`; resolves provider/model/api key env/api base |
| `Session` | `chat_workflow/session.py` | One conversation: IO, its own PydanticAI transcript, config, its turn budget, optional parent/children, `active`; `run(step)` runs a step under the budget and active flag; `spawn` creates a clean child that shares the budget |
| `SessionLog` | `chat_workflow/session_log/` | The run's record: the message list, the `StepCall` tree (every atomic and composite call with its inputs, output and children), the message slice each atomic call owns, and the detached conversations made beside it. The depth-0 call's output is `final_result` |
| `DetachedConversation` | `chat_workflow/session_log/detachedconversation.py` | A conversation made beside a session's transcript — the rule judge: its own message list, result, error and duration; audit-only, never replayed into the session's turns |
| `WorkflowStep` | `chat_workflow/workflow_step.py` | One turn loop over a `Conversation`: intent, the session turn budget, the last-turn shape |
| `Conversation` | `chat_workflow/conversation/` | The one model call: transcript, answer tool, transport/unusable/output budgets |
| `CompositeWorkflowStep` | `chat_workflow/decorators/` | Calls atomic and composite children with the same `Session` |
| `AgentResponse` / `AgentIntent` | `chat_workflow/models/` | A discriminated union of continue and success + value; the answer is a tool call |
| `LLMValidated` | `chat_workflow/mixins/llmvalidated.py` | Runs `Validation(...)` rules through the model |
| `BlobSyncMixin` | `chat_workflow/mixins/blobsyncmixin.py` | Materialises annotated fields to files after success |
| `Component` | `workflows/workflow/component.py` | The generated component: a class with a Pydantic model and workflow steps |
| `ComponentSourceCode` | `workflows/workflow/component_source_code/componentsourcecode.py` | The generated Python source for a component |
| `WorkflowSpec` | `workflows/workflow/workflow_spec/workflowspec.py` | The workflow spec: name, analysis, diagram, inputs, outputs, and component specs |
| `WorkflowInterface` | `workflows/workflow/workflow_spec/workflowinterface.py` | The interface step's result: the components and the steps each performs |
| `ComponentSpec` | `workflows/workflow/component_spec.py` | The component contract: name, purpose, scope, owner, required inputs, output, steps |

`WorkflowSpec` is the **workflow spec**, not a runtime workflow. A runtime workflow
is an atomic or composite workflow step. Further vocabulary:
[domain concepts](reference/domain-concepts.md).

## Documents

A document's home is a property of the document, not of the component, the
process or the person who ran it. Requirements, artefacts, evaluations and
generated code are all documents in one store, distinguished by `type` and
metadata; composition is by reference, with no single top level.

The store is **not in this library**. Persistence is separate libraries
(proposed; not yet implemented): a contract package (`document-store`) and
implementations (`document-store-files` now, `document-store-enterprise` later),
one class per module. The library keeps returning typed results; a failed
semantic rule is a typed `ValidationError` whose message the model continues
from. The record shape, `owning_role`, releases, the local layout and the
deferred interface are in [document store](reference/document-store.md).

## Turn contracts

Eight rules shape a conversation, independent of any one step's prompt:

- **A success carries the result, not a message.** `Success` has no `message`
  field: the object is the answer. A success cannot ask a question because
  there is no prose to ask with; a question belongs to `Continue`.
- **Each intent is its own output tool.** `Continue` and `Success` are
  registered as separate output tools, so a success has no `message` field to
  fill and a continue has no `result` field. The schema enforces the shape; a
  validator is not needed to reject a mixed one.
- **The turn bound belongs to the session.** One budget is shared by every
  step in the session tree; entering a step does not reset it. The framework
  default is a runaway guard, not a task allotment, and a step cannot shorten
  it. The caller that hosts the session may replace it with a `TurnBudget`, or
  with `None` for no bound: then the conversation ends only on success, with
  no last turn and no forced final shape.
- **Changed drafts are shown again; unchanged drafts finish.** A confirmation
  returns the draft it was given or a corrected one. The framework shows a
  changed draft through the same proposal turn and asks once more; an
  unchanged draft closes, with no second approval.
- **A proposal is one turn.** The proposal says one lead-in, the rendered body,
  and one confirm question. The renderer only renders the body, so a
  deterministic proposal reads as a proposal rather than a field dump.
- **The confirmation is inside the step's turn loop.** A chat-on atomic step's
  result is shown and read in the conversation that produced it. A typed
  `Yes` closes without another model turn. A `No(reason)` records the reason as
  the user's turn and injects one `[framework]` system turn, then the same loop
  takes the next turn in the same conversation. There is no confirmation step,
  no second brief, and no re-run of the step: the step's own brief and rules
  stay in force. The injected turn has its own transcript kind, so a reader and
  the judge can see it was not the user.
- **A turn says only what its shape can say.** A success carries the result and
  no prose, so it cannot also ask; a question is a `continue`. A continue says
  what it has to say in that message; the framework cannot complete a promised
  list the model did not give.
- **A turn is not a repeat.** An identical continue message is not a new turn:
  it is fed back with a correction, so a model that did not read the answer it
  was given cannot loop.
- **A result its own rules reject is a turn when the step opts in.** A
  rejection is about the result, not the sample: every retry answers from the
  same history, so a rule that failed for a fact the user has not given cannot
  be repaired by resampling. With `chat_on_retry=True` the rejection is fed
  back as a correction turn — fix it from the conversation, or ask for what is
  missing — and the conversation continues until the session's budget is
  exhausted. The default is off: a step that did not opt in ends on the
  rejection. On the last turn the rejection is raised rather than asking a
  question it cannot get answered; a session with no bound has no last turn and
  ends on success.

A question the schema already fixes (the three interaction preferences) is
asked by the framework, not left to the model: the answer is a parameter to
the derivation, so the question cannot be skipped or paraphrased away.

## Rendering a typed result

A result record is internal; the proposal is for a person. The record renders
itself — `Renderable.render(context)` in `chat_workflow/rendering.py` — so the
shape and the user's words live together instead of in a parallel formatter.
The default projection shows every public field: a `UserLabel` supplies its
phrase when present, and an unlabeled field falls back to its name with
underscores read as spaces. A confirmable result that renders no content is an
error, never a silent acceptance.

- **Audience** — always the user. A developer reads the transcript; there is
  no separate developer rendering.
- **Context** — `RenderContext(surface, max_line)`: `chat` or `cli`, and the
  width a line may reach. A record that needs another record's words carries
  them itself: `StructField.field_type_hint` is the domain spec's phrase for
  the type, copied when the structure is derived.
- **Format** — line-oriented plain text. `- ` bullets, no tables, colour,
  HTML, markdown emphasis or headings, or code fences. Long lines wrap at word
  boundaries to `max_line`.
- **Guardrail** — `render_result` validates every block before it reaches the
  transcript and rejects what would display incorrectly: control characters,
  HTML, markup, table pipes, and an unbreakable word wider than the line. It
  does **not** police vocabulary: a renderer must not add schema labels, but a
  user's own domain may legitimately say "consumer" or "format", and censoring
  it would be wrong. A list renders item by item; an empty list renders
  nothing.
- **An empty list is the component's decision.** A step that needs at least
  one item declares `Annotated[list[X], Field(min_length=1)]`; a plain
  `list[X]` allows an empty answer, and the result's other fields say why.
  The framework imposes neither rule.

## The model path

There is one path from the library to a model: `Conversation.send()` in
`chat_workflow/conversation/`. A workflow step, the rule judge, and an eval's
user simulation are all conversations. Nothing else imports a provider SDK.

- **Every step and the rule judge reason.** Their requests carry an explicit
  reasoning effort (`medium` on the OpenAI gateway). The portable `thinking`
  switch alone is not enough for a dynamic gateway model id: PydanticAI has no
  profile for it, so no effort is sent and the provider returns no reasoning.

- The answer travels as two forced output tools — `continue` and `success` —
  registered with `ToolOutput(..., strict=True)`. `response_format` is not
  used: the endpoints behind this model accept it and ignore it; a tool's
  schema is enforced on the same route. Each shape is its own model, so a
  success has no message field and a continue has no result field; Pydantic
  validates the chosen shape, and no prompt sentence describes it.
- A caller that needs one structured answer reads it with
  `Conversation.ask()`: the success result, or `InvalidResponseError` when the
  turn did not return one. The rule judge, the eval judge and the confirmation
  channel use it; they never unwrap a turn by hand.
- The transcript is PydanticAI's message list — thinking, tool calls, tool
  returns, retry prompts and the final answer. `transcript.render` projects it
  into the audit and user views; `render_session_tree` renders each session in
  a tree, and `render_call_trace` walks the `StepCall` tree. Every step is a
  call frame (name, inputs, output); a composite owns the turns in the gaps
  between the calls it made. A projection reads only the session log.
- A conversation made beside the session — the rule judge — is a
  `DetachedConversation` on the `SessionLog`: it owns its own PydanticAI
  message list, keeps its failure and duration, and is rendered only in the
  audit view. It never joins the session's turns, so the judge's prompt cannot
  be replayed to the user or graded as a conversation turn.
- Retry policy, one class per failure: transport failures are the provider
  SDK's resend; a response with no usable content is resampled invisibly; a
  rejected answer is a visible retry carrying the validator's own complaint; a
  tool failure is a tool result the model adapts to. The session budget bounds
  every model request.
- The session's last allowed turn offers `FinalResponse` (success only, no
  continue), so a run that has used its budget cannot ask another question.

### File steps

A step that returns a `FileArtifact` returns the file, not a field in a JSON
result. The content has three transports:

- **structured**: the model returns the content in the `FileContent.content`
  field. It is a JSON string, with the escaping that implies.
- **tool**: the model creates and edits the file with the file editor tools;
  the final message is a completion signal, not the content. The file
  on disk is the result, and it must exist before the step can succeed.
- **text**: the model's answer is the raw file content.

The tool transport is the default for generated code: Python in a JSON field is
hard to write and impossible to debug, while a file can be viewed and edited.
The tools are bound to the output path and split one per action (`view_file`,
`create_file`, `replace_in_file`, `insert_in_file`, `undo_edit`); the path is
not a parameter, and `replace_in_file` requires both the old and the new text.
The prompt states the path.

Validation is the object path's: the artifact's content is checked by
`validate_content` (deterministic) and by the same `_validation_rules` judge
(`_judge_payload` includes the content). The step's `result_validator`, the
rejection turn, and the transcript are shared with the object turn loop. A
rejected file is retried as a session turn; the session budget, not a separate
retry count, is the bound.

## Session and prompt architecture

There is one recursive `Session` concept. The top-level conversation and a
meeting spawned inside it are the same class:

- `parent`, `children`, `budget`, `active` and `spawn` are the tree. A child
  gets the same user, config and turn budget, a new `SessionLog`, and empty
  `state.messages`; the brief is passed as parameters to the child's step.
- `active` is the one flag. `Session.run(step)` sets it while the step runs.
- `Session.run(step)` sets the budget and `active` and runs the step. A
  decorated step opens a call frame; the depth-0 call's output is the session's
  `final_result`, so a direct call and a `Session.run` call agree. `run` does
  not set instructions, greet, or sign off. The call is explicit in the CLI and
  the eval harness; the decorators never auto-wrap a nested step.
- A chat-on step's result is confirmed inside its own turn loop: the result
  is rendered as the proposal turn with one confirm question; a typed `Yes`
  closes; a `No(reason)` records the answer and one `[framework]` turn, and
  the same loop takes the next turn. A chat-off step has no user, so it has
  no confirmation. The step's own brief and rules stay in force; there is no
  confirmation step and no second brief.
The prompt and history belong to the step:

- `prompt` = the step's prompt: the `## Types` for its input types, its
  `## Inputs` (each input's type, presence and value), its docstring
  (procedure), the default prompt, the `## Conversation checklist`, and the
  result model's class-level rules. The input and output schemas are Pydantic's;
  the output schema is carried by the answer tool, so the prompt never names
  the output type. The default prompt lives on `WorkflowStepConfig`, so a
  derived config replaces it whole. There is no session instructions section.
- A step's request history is its own turns — the messages it appended since it
  started — plus any context supplied when it was constructed. The session
  transcript is the log; an earlier step's turns and prompt are not replayed
  into a later step. A framework correction is a framework turn in the step's
  record.
- The checklist is declared on the step (`conversation_validation_rules`,
  defaulting to `DEFAULT_RULES`, each a `ConversationCriterion`). It is rendered as `## Conversation checklist`
  and is the list the judge applies. It states the standard, not instructions:
  what the agent should do is the docstring and `WorkflowStepConfig`.
- `AgentResponse` is the discriminated union of the two turn shapes; each is
  registered as its own output tool (`continue`, `success`), so the
  schema — not a prompt sentence — owns the protocol. No authored prompt says
  "return JSON", "put the text in message", or "never reply with plain text".
  A structurally rejected answer is retried with the validator's own complaint; a
  transport failure is resent; a blank or thinking-only response is resampled
  invisibly. A semantic rule failure is not a retry: see
  [rules and authority](reference/rules-and-authority.md).
- A response that is not an answer — the model's own reasoning, another API's
  object, an empty object — is not replayed as an assistant turn. The answer
  schema and the answer tool still enforce the envelope; a truncated or
  non-answer sample is retried as a fresh provider sample.

## Data flow

1. The CLI discovers workflow entrypoints, constructs a root `Session`, and
   runs the top-level step through `Session.run`.
2. A workflow step assembles its own prompt — its docstring, its
   parameters, the checklist and the result's rules — and sends it through
   PydanticAI. Its request history is its own turns; it appends them to the
   session transcript, which is the log.
3. `providercatalog.ProviderCatalog.build_model()` resolves the credential from `api_key_env`
   and points PydanticAI at `api_base` (or `OPENAI_BASE_URL`).
4. The model returns a call to the `answer` tool; the discriminated
   `AgentResponse` validates it. A `success` result runs the business-rule
   validator and the blob mixin, then returns the typed value; a rejected
   answer is retried with the validator's complaint.
5. A composite workflow step loops over atomic children, feeds gaps back into
   refinement steps, and returns the final typed result. Its children share the
   session and its conversation; a child session created with `spawn` gets a
   clean context.

## Decisions

| Decision | Alternatives | Requirement |
|---|---|---|
| Cloudflare AI Gateway is the eval/CI provider | Direct OpenRouter/OpenCode keys per repo | R5: one credential, failover, analytics |
- **A step's tools** (`conversation/`, `workflow_step_config.py`): plain
  functions passed as `tools=[...]`; the signature is the schema the model is
  given, and `deps` is what a tool receives from the caller. A tool that raises
  becomes a `ToolFailed` result the model reads and adapts to; a malformed call
  is a retried tool return under the answer's budget.
| The answer is a forced `answer` tool call | `response_format` / JSON-mode prompting | The endpoints accept `response_format` and ignore it; a tool's schema is enforced on the same route |
| Agent sampling uses the configured temperature | Pinning to 0 for determinism | The model is stochastic; the eval must resemble production, and 0 is not deterministic anyway |
| `unittest` for the eval harness | pytest | Evals need module discovery and a wall-clock timeout wrapper |
| Pyrefly, zero-diagnostic gate | basedpyright, mypy, committed baseline files | No baseline to drift or re-key; a diagnostic is fixed in the code |
| No server or database | Web service | The library runs in the caller's process |

## Security and operations

- Secrets live in the environment / untracked `.env`; the committed
  `.env.example` documents the two variables (`OPENAI_BASE_URL`,
  `OPENAI_API_KEY`).
- CI passes the gateway token only to the eval step, and skips that step for
  dependabot and forked PRs (no secrets, so it could only fail).
- Evals run under `scripts/run_with_timeout.py`; transcripts are uploaded
  even when the run fails.
