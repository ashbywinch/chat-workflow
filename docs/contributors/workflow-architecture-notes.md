# Workflow architecture — interface, implementation, and correction routing

A design note. It records why the workflow was reshaped, the principles behind the
split, and the questions still open. It is not a specification; the PRD and
TECHSPEC remain authoritative for requirements and architecture.

## The failure that started it

The full pipeline eval failed on the diagram. The model returned the whole
`WorkflowSpec` as JSON; the diagram field collapsed to a single line; the
validator rejected it; the review step re-emitted the whole spec; the session
budget was exhausted. Fixing the transport exposed a design question: what owns
the workflow's architecture, and how does a correction reach an artifact after
it has been made?

## What was wrong

- The spec asked the model to re-emit records it already had — inputs, outputs,
  components, name. That is transcription, not judgement, and it fails on large
  objects.
- The diagram was a JSON string field, so newlines had to be escaped. A file
  artifact removes the transport problem.
- The review (`refine`) returned the whole spec. The framework already decides
  approval: the result is shown, the user says yes or no, and a no puts the
  reason into the same conversation. The review duplicated that and looped.
- The judged artifact was assembled by a composite. A composite has no prompt,
  so the architecture had no conversational owner to receive a rejection.
- Evidence was missing: generated files were not preserved, so the failure was
  diagnosed from the last error rather than from every attempt.

## Principle: the workflow owns the interface, the component owns the implementation

| Workflow — interface and composition | Component — implementation |
|---|---|
| component contracts: name, purpose, scope, owner, inputs, output, steps, handoffs | fields, validators, conversation, code |
| the set of components and how they connect | how a component does its work |

A component is a domain noun: one artifact kind the person names, keeps, and
can point at. It is not a nouned verb or an agent noun — "Emailer", "Sender",
"Manager" — which names the activity or the person doing it. A step is a verb:
something done to that artifact. Emailing, sending, reviewing, approving,
publishing, filing, or updating an artifact is a step of the component that
owns it, not a new component. A new component exists only when the work
produces a distinct artifact kind with its own name, audience, or record.

- `ComponentSpec` is the workflow's contract value. The workflow setting it is
  not reaching into the component's internals; it is the owner updating its own
  interface.
- The implementation depends on the interface, not the reverse (dependency
  inversion; ports and adapters). A component never changes its contract; it may
  report that the contract is impossible.
- A changed contract invalidates the implementation. It is rebuilt from the new
  contract, not edited across the boundary.

The OO reading: Parnas on information hiding (the architecture decision lives in
one module, not split across two), Fowler on feature envy and data classes (the
behaviour belongs with the data, or the data with the behaviour), Evans on the
aggregate root (one entry point for a consistency boundary), Meyer on design by
contract (the architecture is an invariant of the composition), Tell-Don't-Ask
and the Law of Demeter (ask with intent, do not reach through), Wirfs-Brock on
responsibilities (who knows the rules versus who changes the part), and DCI
(the architecture is a context in which components play roles).

## Deterministic and non-deterministic work

- **Deterministic:** assembly from records, rendering, mechanical checks, file
  writes, approval. Fast, cheap, exact, reproducible.
- **Non-deterministic:** design judgement, semantic critique, conversation with
  the user. Slow, costly, capable of responding to criticism rules cannot encode.

The rule that follows: an artifact's rules live on its model, and the framework
puts them in the creating step's prompt and in the judge. No rule is jammed into
a prompt by hand; if a creator does not see the rules of what it is judged on,
the framework is what needs fixing.

## A non-deterministic `WorkflowSpec` updater

How it would behave: read the spec and the criticism, identify the target, and
propose a change. A semantic change to the design is a contract change and
belongs in the interface owner's conversation; a rendering change is redrawn.

Three ways it could update:

- **Full re-emission.** The model returns the whole object. Schema-constrained,
  but it reproduces the document and collapses large strings; observed to loop.
- **Patch or commands.** The model names the field and the intent, or an edit;
  the record applies it and validates. Compact, minimal, reproducible, and it
  keeps the model away from unrelated fields.
- **File editing tools.** The model edits the artifact directly; small,
  incremental repairs, but constrained generation is lost and syntax errors
  become possible.

What it would lose: constrained decoding, reproducibility, minimality, and
provenance; it may "fix" unrelated fields, and it costs tokens and retries.
What it gains: semantic repair, answering criticism the deterministic layer
cannot judge.

Best of both: the record stays deterministic and owned; the model is an advisor
that returns a verdict, issues, or commands; the application and validation of
those changes are deterministic; only the artifact that genuinely needs
judgement is model-authored. The rules stay on the model.

## The decided shape

- **One rule set on `WorkflowSpec`**: architecture, gaps, ownership and
  coverage. The rules live on the model, so the framework puts them in the
  creating step's prompt and in the judge. `WorkflowSpec` carries the analysis
  it designs; a rule such as "every analysis step is performed by exactly one
  component" cannot be judged without it.
- **One atomic interface step** creates the interface: the components, their
  steps, inputs, outputs, owner and handoffs, from the records. It is chat-on,
  so it has a conversation. Its rendered result includes the diagram, produced
  deterministically from the interface, and the user approves or rejects the
  whole result in that same conversation. A rejection is a turn in the same
  conversation.
- **The diagram is a projection in the approval**, not a step and not a rule.
  The renderer is deterministic; if the interface is valid, the diagram is
  valid. The rules judge the design, never the diagram text.
- **Gap analysis is a rule**, not a step or artifact: every analysis step is
  performed by exactly one component, every input reaches a component, every
  output reaches its consumer, and the split is architecturally sound.
- **Chat-on during retry is a per-step option, default off.** When on, a
  rejected result has two endings: fix it and resubmit, or return a `continue`
  with a question to the user. The validator's reasons and a framework
  retry-policy section are already in the conversation. The session budget
  bounds the loop; there is no separate retry count.
- **The composite only orchestrates**: call the design step, assemble the
  record, run the implementation steps. It has no prompt, no confirmation and
  no validation.
- **The implementation depends on the contract.** A contract change invalidates
  the implementation; it is rebuilt from the new contract, never edited across
  the boundary.

Removed by this shape: the `GapAnalysis` step and artifact, the `Diagram` step,
the `Architecture` step and its field, and the workflow `refine` call.

## What was implemented

1. `WorkflowSpec` carries `analysis: ProcessDefinition`; the assembled spec and
   the judge see the process the design was made from.
2. `ComponentSpec.steps` records the analysis steps each component performs.
3. `WorkflowInterface.design_from_chat()` is the one atomic chat interface
   step. It creates the components and their steps from the records, carries
   the component rules on its return model, and its render includes the flow.
   The `ComponentSpec` and `GapAnalysis` conversations are no longer in the
   pipeline.
4. The diagram is a deterministic projection: `WorkflowDesign.render_diagram()`
   renders `.mmd` text from the records. No model writes the diagram, and no
   rule judges its text.
5. `chat_on_retry` is a step option, default off. A chat-on-retry step gets the
   framework retry-policy section; a rejection becomes a correction turn with
   the two endings, bounded by the session budget.
6. The workflow `refine` call is gone. The interface step's own confirmation is
   the approval; the composite only assembles and runs the implementation
   steps.
7. The pipeline eval follows the new flow and keeps the gates and the evidence
   rules.

The coverage rules that need the records are checked deterministically against
the interface result before the user sees it; the remaining architectural
questions are judged on the assembled `WorkflowSpec`.

## Process lessons

- Preserve every generated file on failure; tag events and prompts with step and
  attempt; read every attempt; aggregate validator failures.
- Never raise a budget to hide a loop; find the step that is looping.
- Rules belong on the model; the prompt is assembled from them, not edited to
  add them.

## State

Landed: deterministic assembly; records passed into component design; `create`
parameters from `required_inputs`; the import check; file artifacts;
malformed-response retry; step and attempt tagging; generated-file preservation;
aggregated failures; the turn-budget debugging rule; the interface step and the
one rule set; `analysis`; `ComponentSpec.steps`; the deterministic diagram
renderer; `chat_on_retry`; the step-owned confirmation; the pipeline eval.

