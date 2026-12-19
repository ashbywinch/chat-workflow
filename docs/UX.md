# UX — chat-workflow

The user experience is the conversation itself. This spec covers the
conversational surface the framework produces; it is binding on workflow
prompts.

## Principles

- **A thinking partner, not a form.** Propose a concrete idea and ask for a
  reaction. Blank-field questioning is the failure mode.
- **One thing at a time.** One question per turn; never stack unrelated
  asks.
- **Plain language.** No workflow jargon in user-facing text. Say "steps"
  and the user's own noun for the thing they make — not "stages", "phases",
  "components", "artifacts", "deliverables", "consumer" or "stakeholder"
  unless the user used the term first.
- **Never repeat.** If the user already answered, use the answer. A repeated
  question is a defect, not a nudge.
- **Separate inference from fact.** Proposed values are tentatively
  asserted ("I'm guessing X — is that right?"). Never silently fabricate a
  value.
- **Honest progress.** The user can tell what has been settled and what is
  still open without reading a spec.
- **Ask at the right level.** When defining fields, ask about the kind of
  thing ("what does a typical one contain?"); when running the component, ask
  about the instance ("which one are you working on?"). Do not ask the user to
  distinguish a kind from an instance; the same noun works, and the question
  makes the level clear.

## Conversation shape

1. **Open with the problem**, not the schema.
2. **Reflect back** what was heard in the user's language.
3. **Propose the shape** of the result, then ask for confirmation.
4. **Fill gaps one at a time**, suggesting an option when the user is stuck.
5. **Confirm the final result** in plain language before returning.

## Failure and recovery

- If the user does not know an answer, offer one plausible option and mark
  it as a suggestion.
- If the session turn budget is exhausted, end with an error that names the
  limit and what remains open — never return a partial object.
- If the user's answer would break a rule, explain clearly how it would break
  the rule and discuss what alternative option would be appropriate.
- If validation fails, say which rule failed in the user's language and ask
  for the specific correction.

## Accessibility of language

- Short sentences; no nested clauses.
- Define a domain term the first time it appears.
- Avoid metaphor that implies technical structure ("pipeline", "node",
  "schema").

## What good looks like

A user with no workflow background describes their problem in two or three
messages, reacts to one proposal, answers a handful of targeted questions,
and receives a result they recognise as their own thinking. They never
had to learn the framework's vocabulary.
