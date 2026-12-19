---
name: eval-triage
description: Diagnose a failing evaluation before changing anything — read the record's full error, prompt and events, name the instruction followed and ignored, choose the layer, and decide whether the default prompt or a class-specific prompt is wrong
---

# Eval triage

This skill is the eval specialisation of the general repair procedure in
`skill://check-discipline`: decide which side is wrong before editing.

When an evaluation fails, stop. The model is capable: the failure is the
prompt, the context, the output contract or the turn budget. Never re-run to see
whether it passes; re-run only to confirm a change, or to test a named
nondeterminism hypothesis. Do not record "model variance" as a diagnosis.

This applies to every eval failure — judge failures, assertions, exceptions,
timeouts and harness errors. A timeout is a conversation failure until the full
transcript and its phase timings prove otherwise.

## Before any edit: read the record

Read the record, not the summary, and read both views:

    python -m chat_workflow.transcript <record> --view delivered   # what the user saw
    python -m chat_workflow.transcript <record> --view audit       # thinking and rejected attempts

The delivered view is a projection; the audit view is the record. The record's
`prompts` field is the exact system prompt each step sent.

Reading means the full delivered conversation, the thinking at each decision
and rejected attempt, the judge verdicts, and the exact prompt from `prompts`.
Event counts, type histograms, validation strings and the error text are not
the record.

Read every session or phase in the record. `duration_s`, token totals and event
counts describe the captured session, not necessarily a whole multi-phase test;
when a phase is missing, say the record is incomplete and do not infer what
happened there.

Post the filled diagnosis block in your reply before proposing any change. A
diagnosis kept in scratch notes or left implicit does not gate the proposal:

- Failing turn (delivered): quote it.
- Thinking (audit): the line that chose the behaviour, quoted.
- Prompt section (from the record's `prompts`): name it.
- Instruction followed: quote it.
- Instruction ignored or missing: quote it.
- Layer: output contract, prompt/context, or turn budget.
- Budget (only when a turn limit failed): quote the delivered turns and
  thinking showing the agent behaved correctly and still hit the limit.

An empty line means no diagnosis. **If you cannot quote the thinking, you have
not read the record.** Do not edit a prompt, a configuration, a budget or a
framework class until every line is filled.

## Choose the layer

- **Output contract or error:** the model was told what to return, but the
  error at the failure point did not say what to do next.
- **Prompt or context:** an instruction is missing, or two instructions
  conflict.
- **Turn budget:** only after the transcript shows the agent behaved correctly
  and still hit the limit. A `Maximum conversation turns` error is where the run
  stopped, not why. Never propose raising a budget until the diagnosis block has
  a quoted thinking line showing correct behaviour; never derive required turns
  as items × fields — that number describes the model's strategy, not the
  workload. A step is never sized by a turn count; split one only when it mixes
  concerns. Check the transcript first, then raise the limit.

## Default prompt or a class-specific prompt

The default is the default for every step. If it is wrong for a specific
class, decide which is wrong:

- improve the default, if the defect is general;
- give that class a non-default prompt, if the defect is genuinely specific
  to it.

Do not paper over a default defect with a class-specific prompt, and do not
change the default for a one-class quirk. The choice is part of the diagnosis.

## Do not append per failure

Read the prompt as a whole and change the instruction that is missing or
conflicting. Adding a line per failed eval grows the prompt, conflicts with
the lines already there, and leaves the instruction that produced the failure
in place.

## Do not blame the model

Never conclude that the model cannot do the task. A failure attributed to the
model, the route or "variance" is not a diagnosis. When the instruction is
ambiguous, read the model's `thinking` to find out why the instruction was not
followed.

## Do not edit without agreement

Changing the default prompt text, a step docstring, a framework rule or a turn
budget is a product decision. Propose the exact change and get the user's
agreement first.

The testing standard is the normative detail — `standards/testing-standards.md`,
or `docs/testing-standards.md` in a scaffolded code repo. This skill is the gate
that keeps the diagnosis before the edit.
