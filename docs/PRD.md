# PRD — chat-workflow

This is the single PRD for the product vision and the library that enables it.
It merges the product requirements (R1–R4) with the library requirements
(L1–L12). The conversational surface is specified in [UX](UX.md); the
mechanics and architecture are in [TECHSPEC](TECHSPEC.md); delivery phases are
in [PLAN](PLAN.md).

## Two layers

| Layer | Who | What they do | What they see |
|---|---|---|---|
| **Process owner** | Non-technical expert or business owner | Creates, runs and improves a process in their own language | The conversation and the resulting process; never object models, prompts, checklists or package trees |
| **Workflow author** | Developer using the library | Defines a component: a Pydantic model for the artifact kind and its workflow steps — object invariants, conversation checklist, and optional brief | The full library surface: Pydantic models, decorators, checklists, evals |
| **Framework contributor** | Maintainer of the core | Keeps the conversation loop, judge, configuration and evals honest | The core code, tests and eval harness |

Vocabulary: [domain concepts](reference/domain-concepts.md) defines component,
step, artifact (kind and instance), brief, workflow spec, and component spec.

The process owner's experience is the product. The author layer exists to make
that experience good and repeatable. The framework layer exists to make the
author layer small and trustworthy.

## Jobs to be done

**When** I own a process and know it well, but not how to specify software,
**I want to** describe it, see a draft, and correct it in my own language,
**so that** I get a process that fits how I actually work without learning a
modelling language.

**When** I am the person the process serves,
**I want** the conversation to behave like an expert thinking with me — not a
form interrogating me field by field,
**so that** I stay engaged and volunteer the context a rigid form would miss.

**When** I am a workflow author,
**I want** a good default checklist and a typed class surface,
**so that** a sensible workflow works out of the box and I only declare what is
specific to my domain.

**When** I am a framework contributor,
**I want** the judge and the end-to-end generation tests to tell me the truth,
**so that** a regression in conversation quality or component generation is
caught immediately.

## Product requirements

### R1 — User-driven improvement

A non-technical person must be able to improve the system according to their
own definition of good, not the vendor's. The system supports this through:

- **Creation:** explicit natural-language elicitation and reflective
  confirmation together. The system asks what matters in the user's language
  and reflects its understanding back for confirmation or correction.
- **Post-conversation reflection:** at the end of a conversation, the system
  reviews improvement signals — for example, the user said “no, not like
  that!” — and offers a concrete improvement to itself for next time. The user
  accepts or rejects it.
- **Planned update sessions:** the user can deliberately open a session to
  update an existing process, rather than only improving it incidentally.

The user never needs to know what an object model, prompt, checklist or package
tree is. The system translates their feedback into the internal changes needed
to improve the process. The mechanism is deferred (see below), but the
capability is a requirement.

Permissions are not part of this system. The requirement is capability, not
authority: a non-technical person can adapt the system. Who that person is, and
what they are allowed to do, is a deployment/tooling concern; downstream tools
may add permissions or choose not to expose the adaptation surface.

### R2 — Thinking partner

The system is a thinking partner. It hides the underlying organisation — the
package tree, object models, prompts and checklists — and helps the user think
intelligently about their process in their own language, using a structured
approach. The result must be that anybody can get a good process without
prompt-engineering or workflow-design expertise.

The system does the structuring. The user can be vague, use examples, or react
emotionally; the system proposes its understanding back for confirmation. The
user is not asked to think like a requirements analyst.

### R3 — Executable operating model

The product is an executable operating model for a business, made of AI
prompts, including an AI prompt designer that can create more prompts and
processes so as to grow the business. Target segments:

1. **Prompt-product sellers** — people selling products based primarily on AI
   prompts, needing a structured way to organise, develop and execute those
   prompts as if they were code.
2. **Business collaborators** — people using a product that collaborates with
   them to create, run and grow a business with a mix of AI and human
   “employees”; primarily solo entrepreneurs at first, but in principle any
   size of organisation.

**Governance.** The product must present a structured approach to constraining
the actions of employees — for example, requiring sign-off from a human
employee or external expert before proceeding. This is an essential part of
AI-in-the-workplace governance. The library does not build a governance
primitive in this phase; the requirement is recorded and deferred.

**Scope.** Software-engineering workflows are a potential use case, not a
current requirement. The current scope is defining, running and improving
processes; broader business planning is not part of the current requirements.

### R4 — Information ownership

Important business information must have clear ownership by a specific expert
role — not just capture by automated functions. The owner is responsible for
maintaining, interpreting and using that information for business decisions.
New business functions must specify an owner; the system makes ownership
explicit rather than ad hoc.

Ownership is a property of the **package tree**, not of each class. Every class
lives in a package; packages nest to form a tree; each node has an owner, like
an org chart. A class is governed by the owner of its package node. How the
owner is recorded is an open question (deferred).

## The definition of excellence

The **workflow author** defines what good looks like for the objects of their
class and for the conversations that create and update those objects. In the
evals, the project authors are the workflow authors; the rubric is ours, not a
vendor imposition.

The library supplies a **good default** so that an author who writes a method
without a rubric still gets sensible behaviour. The default set applies to
every method; a method can add its own rules with
`conversation_validation_rules`.

### Three separate things

| Kind | What it is | Where it lives | Enforced by |
|---|---|---|---|
| **Object invariants** | Object quality. Must be true after construction and after a workflow step modifies the object. | Pydantic fields, `Validation(...)`, model validators | Pydantic validation |
| **Brief** | How the conversation should proceed. A skill or business-process description. | Method docstring. Optional; a good default is the goal. | Prompt construction |
| **Conversation checklist** | What a good conversation looks like. | The workflow step (`conversation_validation_rules`), with the framework default | The eval judge |

The object invariants are not judged by the conversation judge. The checklist is
not object quality. The brief is not the checklist; the docstring describes how
the conversation should proceed, the checklist evaluates whether it did.

A rule's home is its kind. A deterministic object rule is a field constraint or
validator; a judged field rule is a `Validation`; a judged whole-object rule is
a model `_validation_rules` entry; a conversation rule is on the step's
`conversation_validation_rules`. The construct names the object or step it
judges, so the judge receives the matching evidence rather than a blob it has
to interpret.

### Rules about rules

A rule is one of three kinds:

| Kind | Example | Evaluated by |
|---|---|---|
| **Deterministic** | “any action has a date” | code — a field constraint or validator |
| **Unambiguous, non-deterministic** | “the minutes capture the actions agreed” | the judge |
| **Ambiguous** | “the description must be specific enough” | nobody — it is a defect |

An **overfit** rule — one example turned into a universal constraint, such as
“Location must be Zoom” — is a fourth defect.

The checkable rules about rules live on the components that carry them:

- `ComponentDomainSpec._validation_rules` — what a quality criterion must be.
- `ComponentSourceCode._validation_rules` — what generated code, docstrings and
  generated rules must be.
- `chat_workflow/conversation_rules.py` and a step's
  `conversation_validation_rules` — the conversation rules themselves; the
  checkable rule about what a conversation rule may say lives on
  `ComponentSourceCode._validation_rules`.

They are rendered into the step's prompt and executed by the judge; a
standards document does not restate them. The principles they are derived from
are:

1. **One requirement per rule.** A compound rule hides one failure behind the
   other. Two attributes of the same thing (“an owner and a due date”) are one
   requirement; two different outcomes are two entries.
2. **A quality word carries its standard.** A word whose standard is intrinsic
   and shared — “concise”, “readable”, “polite” — is fine. A relation whose
   other end is unstated — “complete” (with respect to what?), “sufficient”
   (for what?), “appropriate” (to what?), “specific” (about what?) — must name
   its reference or be replaced by the parts that must be present.
   Non-deterministic is not ambiguous: never demand a mechanical test for
   “concise”.
3. **No example values as constraints.** An example belongs in the exemplar,
   not in the rule.
4. **Mechanical rules are code.** If a machine can decide it exactly, it is a
   field constraint or validator, not a judged rule. A deterministic rule
   written as a judged rule is a defect too.
5. **A rule is decidable from the artifact instance it judges.** If the
   instance does not carry the fact the rule needs, add the field or drop the
   rule.
6. **A rule does not repeat a field constraint or validator.**
7. **A rule names the artifact instance it judges.** A judged object rule is decidable
   from the object alone; a derivation or provenance eval rule names the step's
   Input and Output; a conversation rule names that step's Conversation. The
   rule's home and wording name the evidence; the judge is not asked to infer
   which part of a trace it may use.
8. **A conversation rule is generic only for universal invariants.**
   Role-specific rules name the step's role, not a required phrase. The turn
   sequence, not the wording, is what the judge evaluates. One property per
   rule; a rule that can only fail on a wording mismatch is too specific.
9. **Scope is the author's intent.** Do not impose a blanket rule about empty
   collections or missing optional facts; the author answers that when it
   matters.
10. **A rule does not ban a word.** The user's own words are always acceptable:
    a word the user uses cannot fail the conversation. A jargon rule states the
    behaviour — use the user's words, explain a term the user has not used, drop
    a term the user says they do not understand — never a list of forbidden
    terms.

The author communicates a rule's fit by where it lives: `Field` or validator
for deterministic, `Validation` for a judged field, `_validation_rules` for a
judged object, `conversation_validation_rules` for a conversation. A rule in
the wrong construct is rejected by the component's own rules about rules.

### Brief and rules

The rules about rules say what a rule may say. This section is about the two
things a step author writes: the brief and the rules.

A step has a **brief**: the step's docstring, which explains how the
conversation should proceed. The **rules** describe the result: what a good
object contains (the object invariants), or what a good conversation looks
like (the conversation checklist). The rendered prompt contains the input
types and values, the output type, the brief and the rules. The judge checks
the conversation against the conversation rules; the object is checked by its
validators and judged rules.

The brief and the rules are different jobs, like the training material for a
new cleaner and the supervisor's checklist. The training material explains the
job and the standard, and how to handle work the checklist does not cover. The
checklist is a short list of results the supervisor verifies. The training
material teaches; the checklist verifies. A checklist item is right when a
result standard is missing; the checklist is not the place to teach. This
analogy is about the two jobs: teaching and verifying.

A second analogy is the coffee shop, for the brief itself. A handbook that
explains the job and the principles — “you are hosting people in our home; make
them welcome; the coffee is the product; if something is wrong, fix it or ask”
— gives the employee context and judgement. A handbook that lists a case for
every mistake — “never say no; if a customer asks for X, say Y; if the milk is
off, do Z” — leaves the employee unable to handle the case that is not on the
list.

Two things the brief never contains:

- **The aphorism: an instruction in the grammar of a fact.** “The list names
  the thing; it does not produce it” and “The minutes are a record, not a plan”
  read as descriptions, so the agent files them as context and does not act on
  them. When the sentence is meant to change what the agent does, write the
  instruction — “Do not produce the contents of an item.” A declarative
  sentence is for a fact the agent needs to know, not for a rule it must obey.
- **The duplicate.** The step's inputs and output say what the conversation
  receives and produces; the field labels say the user's words for it; the
  rules say what a good result is. A brief that repeats one of those gives the
  agent two places to look for the same fact. When the copies drift apart, the
  agent follows the brief and the rule is lost. If the brief needs the fact,
  it names it once — in the layer that owns it.

The brief specifies anything important about the conversation's context, tone
and structure that is not already evident from the inputs and output. It does
not contradict a conversation rule.

The brief and the rules must be simple, clear, comprehensive and
non-contradictory enough that an agent can act confidently and with
initiative. The brief is good enough when the agent can handle a user message
the brief does not name. When it cannot, ask in this order:

1. Did the brief explain how the conversation should proceed? If not, explain
   it more clearly. This is the usual fix.
2. Is a result rule genuinely missing? If so, add a rule that describes the
   result, not the wording.
3. Is the brief or the rule set now contradictory or too long to follow? If
   so, remove or merge.
4. Is the step doing too much? Split it.

Never add a rule that forbids a word. The user may use any word, and the
agent must be free to answer in the user's language. The user label is the
default only when the user has no words of their own.

Do not add a sentence per failure. A set that grows this way becomes a list of
exceptions; the agent follows the latest sentence and loses the purpose. A
brief that explains how the conversation should proceed and a small set of
result rules lets the agent handle a user message we did not anticipate.

The same restraint applies to the library. The brief and the rules are
content; the library is the machinery. A failure is fixed in the content
unless the machinery is genuinely missing a general mechanism. A new hook,
flag, or correction path for one conversation is a special case in the
library, and it makes the next fix harder. A library feature must serve a
class of workflows, fit the existing architecture, and make component
authors' work easier; otherwise the fix belongs in the brief, the rules, the
schema, or the labels.

### One conversation, one session

A conversation is one **session**. A meeting inside it is also a session,
created by its parent. The same concept serves every depth: a receptionist is a
step running in a session that creates child sessions for the meetings it
routes to.

- **Each session has its own context.** It accumulates what was said in that
  session and does not inherit the parent's turns. What the child needs to know
  is passed as parameters to the child's step. The tree of sessions is the whole
  the user saw.
- **The step owns its part of the rendered prompt.** The step's prompt is its
  brief, its parameters, the conversation checklist and the result's rules.
  The response schema owns the protocol. The rendered prompt never restates
  another layer.
- **Every rule has a how and a validation.** The how is the brief; the
  validation is the checklist. The checklist is declared on the step, rendered
  into the prompt as its own demarcated section, and is the same list the judge
  applies. The two complement each other; neither paraphrases the other.

### The epistemic principle

The two apparently competing ideas — “propose one thing at a time” and “show the
complete picture” — are one principle:

- **Unknown details:** when the assistant proposes something the user has not
  said or agreed, it introduces one such hypothesis at a time and asks for
  confirmation. It never infodumps a batch of guesses.
- **Agreed details:** once the user has said or agreed the material, the
  assistant may synthesise it into a complete draft and present it for
  approval. This is the “circulate the draft after the meeting” move; the
  draft is labelled as a draft, not asserted as fact.

Unknown → one at a time. Agreed → synthesise into a draft for approval.

### Default conversation checklist

The framework defines this default once in
`chat_workflow/conversation_rules.py` and applies it to every method. A
method's `conversation_validation_rules` adds its own rules to the floor;
declaring nothing gives the default.

1. **No hypothesis dumps.** When the assistant proposes something the user has
   not said or agreed, it introduces one such hypothesis at a time and asks
   for confirmation. It never presents a batch of guessed details as if they
   were established.
2. **One ask at a time.** Only ask the user one question per turn.
   ✓ "Which is more urgent for you: speed or accuracy?" — one question with a
   choice. ✗ "Is speed more urgent? Is accuracy also a problem?" — two
   questions.
3. **Complete draft only from agreed facts.** The assistant may present the
   complete draft in one message for approval only when every element is
   grounded in what the user said or agreed. It labels the result as a draft
   for approval rather than asserting it as fact.
4. **No repetition.** It does not ask again for information the user has
   already given.
5. **Incorporates context.** It builds on what the user has said rather than
   restarting or ignoring it.
6. **Uses the user's words.** It uses the user's words for their work. It
   introduces a term the user has not used only when it explains it in plain
   words in the same turn, and it drops the term if the user says they do not
   understand it. A word the user uses is always acceptable.
7. **Natural conversation.** The conversation feels natural and not like an
   interrogation or like talking to a robot.
8. **Thinking partner, not a form.** It proposes concrete ideas grounded in
   what the user said and asks for a reaction, rather than interrogating the
   user field by field. A follow-up question on the point under discussion is
   fine; the failure is an unrelated open question that ignores the user's
   last message. When the user rejects a proposal or asks for the assistant's
   opinion, it responds with one concrete alternative proposal or
   recommendation.
9. **Explains purpose.** It explains what the conversation is trying to
   achieve and why.
10. **Listens first.** It asks open-ended questions and absorbs what the user
   says before proposing structure.
11. **Infer what you can.** Where the inputs and your domain knowledge let
   you reasonably infer a value, infer it and ask the user whether the
   inference is correct. Where they do not, have an open conversation about the
   artifact as a whole first — not about its fields — and narrow to individual
   fields only after that, if the user still has not covered them.

### Author additions

An author can add method-specific rules to the checklist. Some rules are too
specific for the shared default — for example, “do not take over the user's
task and produce the artifact for them” applies to design conversations, not to
a component whose job is to produce the artifact. Such rules live on the
methods that need them, not in the shared rule module.

## Library requirements

### L1 — Valid typed output or explicit failure

A flow produces a valid Pydantic value or fails with a named exception. It never
returns a half-filled object. Missing or contradictory information ends in a
failure the caller can handle.

### L2 — Composition in ordinary Python

Authors compose workflows with `@atomic_workflow_step` and `@composite_workflow_step`.
Control flow stays in Python: `if`, loops, nested calls. Deterministic
sequencing is code, not brief text.

### L3 — Object invariants live with the data

Field descriptions, `Validation(...)` rules and business-rule validators are
attached to the model. All invariants must hold after construction and after a
workflow step modifies the object. Workflow steps that return a newly
constructed Pydantic instance are validated by construction; a method that
mutates an existing instance must return a validated instance (construct a new
one or revalidate before returning). The current workflow path returns
constructed instances, so the normal path is covered; this requirement closes
the in-place-mutation gap.

### L4 — Conversation checklist on the method

The checklist is declared on the workflow step with
`conversation_validation_rules`, a list of `ConversationCriterion` values
(a label and a pass/fail condition). The
framework applies its default set to every method; a method's declarations add
to it. The judge consumes the method's checklist.

### L5 — Brief is optional

The method docstring is the skill/process description. It is optional; a good
default is the goal. Deterministic control flow is always in code, never in the
brief text. A blank docstring must not mean “no instructions”; it means
“use the default.”

### L6 — The step owns its conversation

There is no session-level opening, closing or instruction layer. Each step's
prompt is its own, and each step sees only the turns it added. A rule that
depends on the conversation's position belongs to the step that runs that
conversation.

### L7 — Any provider, one configuration

Provider, model, temperature and timeout come from `config.json`; credentials
come from the environment. House traffic goes through Cloudflare AI Gateway.

### L8 — Evaluation is layered and honest

- **Deterministic unit tests** are the gate; no LLM calls.
- **One-shot evals** use a fixed input and a real model, and assert the typed
  result. No user bot, no judge.
- **Multi-turn judge evals** are the point of conversation-quality testing. The
  judge applies the class checklist and reports per-rule verdicts.
- **End-to-end generation evals** are critical: generate a component, compile
  it, import it, run it and validate the result. If any stage fails, the eval
  fails at that stage, immediately, with the generated code preserved.
- The judge never runs before the workflow produced a valid typed result. A
  workflow failure is never reported as a conversation-quality failure.
- **Conversation validity is a release requirement.** A release must not ship
  a workflow whose conversations violate the checklist above: repetition,
  schema vocabulary, unanswered suggestions, silent completions, or a
  fabricated value are release blockers, not prompt preferences. The
  conversation suite is the evidence for that requirement.
- **The conversation suite is a required merge check.** A PR does not merge
  while it is red, and a release does not ship with it red. It runs on every
  PR and before a release. Unit tests, lint, types, docs links, and coverage
  run with it. A failure is investigated and fixed, never re-run to see
  whether it passes: [an eval failure is a
  defect](testing-standards.md#an-eval-failure-is-a-defect).

### L9 — Blobs and large artifacts are first-class

A field can materialise to a file on disk instead of inflating the JSON result.

### L10 — No auth, no server, no database in the library

The library is a single process, one conversation at a time. It has no auth,
no permissions, no server and no database. Multi-user operation, auth,
persistence and hosting belong to the product layer.

### L11 — Ownership is a package-tree property

The library models ownership on the package tree, not on individual classes.
The recording mechanism is deferred.

### L12 — The default must be good

A method with no checklist and no brief should still produce a good
conversation. The default checklist and the default brief are therefore
part of the product quality bar, not an afterthought.

## Evaluation model

Build-time evaluation belongs to the author/framework layer. Post-release
user-driven evaluation belongs to the process owner (R1); the two must not be
confused.

| Layer | Who runs it | What it answers |
|---|---|---|
| Unit tests | Author/contributor | Does the code obey its contract? |
| One-shot evals | Author/contributor | Does the rendered prompt produce a valid typed result from a known input? |
| Judge evals | Author/contributor | Did the conversation meet the author's checklist? |
| End-to-end generation | Author/contributor | Can the system generate a component that compiles, imports and runs? |
| Post-release reflection | Process owner | What should improve next time, in the user's own judgement? |

The judge is the executor of the author's checklist. It is not a separate
opinion and it is not optional for conversation quality. It reports the
verdict — the rule, the evidence and why it failed — and never proposes a
correction; the author diagnoses from the verdict and the transcript.

## Constraints

- **Cost:** development and CI evals call a real model. Every run is bounded
  (turn limits, timeouts, token reporting); incremental evals are the local
  default. The full conversation suite runs on every PR, before
  release, and weekly. It is a required merge check: a PR and a release both
  need a green run.
- **Longevity:** the library is version 0.1 and explicitly unstable. Public API
  changes are allowed; there is no backward-compatibility promise.
- **Backups:** the library holds no user data and writes no files. Persistence is
  provided by separate persistence libraries (a store contract plus
  implementations) and is a product-layer concern; eval transcripts are local
  files, and losing them is acceptable.
- **Monitoring:** no service to monitor. The signals are eval transcripts, the
  token/cost report, and named exceptions.
- **Auth:** none in the library. The product layer may add it; downstream tools
  may add permissions.
- **Scale:** one process, one conversation at a time. Concurrency, multi-user
  operation and hosting are the product layer's concern.
- **Hosting:** a developer machine or a CI runner. No server, no database.
- **Governance:** human/expert sign-off is a product requirement, deferred; no
  library primitive in this phase.
- **Scope:** process definition, execution and improvement. Software-engineering
  workflows are a potential use case, not a current requirement. Broader
  business planning is not part of the current requirements.

## Success measures

- A new workflow author can go from the README to a running flow in under an
  hour.
- A class with the default checklist produces an acceptable conversation
  without the author writing a rubric.
- The eval suite catches a prompt regression — repetition, jargon, fabrication,
  hypothesis dumps — before a human reads a transcript.
- End-to-end generation fails immediately when a component cannot be generated,
  compiled, imported or run.
- A non-technical process owner can improve a process through natural-language
  feedback without seeing the internals.
- Every complete flow returns a model that satisfies its own invariants.

## Non-goals

- Auth, permissions, multi-user operation, a server or a database in the
  library.
- A general business-planning tool.
- A fixed vendor-defined definition of good that the author cannot replace.
- Deterministic control flow expressed in the brief.
- Backward compatibility for the 0.1 library.
- A full governance/sign-off system in this phase.

## Deferred decisions

| Decision | Direction / notes |
|---|---|
| Governance and sign-off primitive | Product requirement; no library primitive in this phase. |
| Org-chart visibility | Probably show the domain role in the user's language, not the technical package tree; decide when building the product. |
| How ownership is recorded | Open; the package tree is the model, the recording mechanism is not chosen. |
| Default brief when the docstring is blank | Deferred. Deterministic control flow belongs in code; the docstring is a brief. |
| Warm-open wrapper design | Deferred. The conversation layer owns “first”; the domain class must not know. |
| Non-technical adaptation mechanism | The capability is required (R1); the mechanism for translating feedback into internal changes is deferred. |
| Judge mechanics | Temperature, model, call shape and report format belong in the TECHSPEC. |
| Product-layer auth, persistence and hosting | Out of scope for the library; belongs to the product layer. |
