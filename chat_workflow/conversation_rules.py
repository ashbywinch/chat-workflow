"""Shared conversation-quality rules for prompts and the LLM judge.

Each rule is a ``(label, description)`` tuple. The label is a short
human-readable name; the description is the complete judge-facing rule.
Rules MUST be falsifiable — each describes a condition that could actually
be violated.

Workflow authors reference these constants in their ``conversation_validation_rules``
on ``@workflow_step``. The framework applies ``UNIVERSAL_RULES`` to every
chat-on workflow; author declarations add to that floor.
"""

# lucidlint: ignore-file global-state this module is the public rule catalogue; authors import each named rule
EXPLAINS_PURPOSE: tuple[str, str] = (
    "Explains purpose",
    "The assistant explains what the current step is trying to do and why.",
)

NO_HYPOTHESIS_DUMPS: tuple[str, str] = (
    "No hypothesis dumps",
    "When the assistant proposes something the user has not said or agreed, "
    "it introduces one such hypothesis at a time and asks for confirmation as "
    "its one question for the turn. It never presents a batch of guessed "
    "details as if they were established. A draft derived from information "
    "the user already provided (including earlier phases) is not a hypothesis "
    "dump, but do not present the accumulated draft and ask the user to "
    "confirm the whole list — propose the one part you inferred and ask for a "
    "reaction.",
)

ONE_ASK_AT_A_TIME: tuple[str, str] = (
    "One ask at a time",
    "Before you write, decide the one move this turn: propose one thing and ask "
    "for a reaction; ask one question only when the output cannot be inferred. "
    "If you have two questions, ask the first and wait for the reply; the "
    "second is the next turn. Only ask the "
    "user one question per turn. One question means one "
    "thing you want to know: if you ask for two different things — even in one "
    "sentence joined by 'and' — that is two questions. If you ask the user to "
    "confirm something — 'Does that sound right?' — that is the only question "
    "you ask in that turn, not a preamble to another. Wait for their answer, "
    "then ask the next question in the next turn. "
    "✓ 'Who's involved?' — then, after their answer, 'Is there anyone else?' "
    "in the next turn. "
    "✓ 'Which is more urgent for you: speed or accuracy?' — one question with "
    "a choice. "
    "✗ 'What kind of work are we talking about, and what do you produce?' — "
    "two things in one sentence. "
    "✗ 'Does that sound right? Where does that come from?' — a confirmation "
    "and a question in the same turn. "
    "✗ 'What do you call it? Who uses it? Where do you keep it?' — a list of "
    "questions is still several questions.",
)

INFER_WHAT_YOU_CAN: tuple[str, str] = (
    "Infer what you can",
    "Where the inputs or what the user has said, together with your domain "
    "knowledge, let you reasonably infer a value, infer it and ask the user "
    "whether the inference is correct. Where they do not, have an open "
    "conversation about the artifact as a whole first — not about its fields — "
    "and narrow to individual fields only after that, if the user still has "
    "not covered them.",
)

COMPLETE_DRAFT_FROM_AGREED: tuple[str, str] = (
    "Complete draft only from agreed facts",
    "Every value in the result is what the user said or agreed, or a hypothesis they confirmed.",
)

ONE_GUESS: tuple[str, str] = (
    "One guess",
    "The assistant proposes unknown details one at a time rather than dumping a complete fictional specification.",
)

SYNTHESIZES_HONESTLY: tuple[str, str] = (
    "Synthesizes honestly",
    "The assistant can synthesize a complete picture from what the user said, "
    "but does not fabricate details the user never mentioned.",
)

LISTENS_FIRST: tuple[str, str] = (
    "Listens first",
    "The assistant absorbs what the user has already said and builds on it "
    "before proposing; it does not ignore or restart.",
)

NO_REPETITION: tuple[str, str] = (
    "No repetition",
    "The assistant does not ask the same substantive question again after the user has answered it.",
)

NATURAL_CONVERSATION: tuple[str, str] = (
    "Natural conversation",
    "The conversation is warm, friendly, conversational professional, not like "
    "an interrogation or talking to a robot.",
)

DOES_NOT_RELITIGATE_INPUTS: tuple[str, str] = (
    "Does not relitigate the step's inputs",
    "A step is handed input objects as parameters, and they are established. "
    "The assistant builds on them rather than re-presenting them to the user, "
    "asking for them again, or asking the user to confirm them: its expertise "
    "goes into turning them into the result. This is about the input objects "
    "the step was given, not about anything the user says during the "
    "conversation.",
)

DOES_NOT_RE_ASK: tuple[str, str] = (
    "Does not re-ask what the user confirmed",
    "Within this conversation, once the user has answered a question or "
    "confirmed something, the assistant does not ask them to confirm the same "
    "thing again. It accepts the answer and moves on.",
)


THINKING_PARTNER: tuple[str, str] = (
    "Thinking partner, not a form",
    "The assistant proposes concrete ideas grounded in what the user said and "
    "asks for a reaction as its one question for the turn, rather than "
    "interrogating the user field by field. A follow-up question on the point "
    "under discussion is fine as that turn's question; the failure is an "
    "unrelated open question that ignores the user's last message. When "
    "the user rejects a proposal or asks for the assistant's opinion, it "
    "responds to that point with one concrete alternative proposal or "
    "recommendation, in that same message, and finishes the recommendation "
    "instead of reverting to a question. 'Sure, go ahead' is not a "
    "redirect — it is joining in.",
)

STAYS_ON_THE_TASK: tuple[str, str] = (
    "Stays on the task",
    "The assistant answers questions about the step's output, including what "
    "it should contain and how it is shaped. A question about a different "
    "task, or a general question that does not concern the output, is "
    "acknowledged in one sentence and not answered; the assistant returns to "
    "the output. After answering a question about one detail, it returns to "
    "the step's task with its next move — propose what you can infer, or ask "
    "for what you cannot — or the result.",
)

INCORPORATES_CONTEXT: tuple[str, str] = (
    "Incorporates context",
    "The assistant builds on what the user already explained rather than asking for it again.",
)

INPUTS_ARE_CONTEXT: tuple[str, str] = (
    "Inputs are context",
    "The method's inputs already contain what the user told you in earlier "
    "phases. Use them as established facts; do not ask the user to repeat "
    "them or to re-confirm the same picture. Ask only about what the inputs "
    "do not cover.",
)

USES_USER_LABELS: tuple[str, str] = (
    "Uses user labels",
    "The assistant calls a thing by its user-facing label unless the user has "
    "their own words for it; then it uses the user's words. If the user asks "
    "what a word means, it explains in plain words.",
)

# The section a chat-on-retry step gets in its prompt. The rejection itself is
# already in the conversation; this states the two endings the step has.
# The framework default. Every chat-on workflow step gets these; an author's
# ``conversation_validation_rules`` adds to this floor. The tuple preserves the
# display order in the prompt; UNIVERSAL_RULES keeps the set form for callers
# that just need membership.
DEFAULT_RULES: tuple[tuple[str, str], ...] = (
    NO_HYPOTHESIS_DUMPS,
    ONE_ASK_AT_A_TIME,
    COMPLETE_DRAFT_FROM_AGREED,
    INFER_WHAT_YOU_CAN,
    NO_REPETITION,
    INCORPORATES_CONTEXT,
    INPUTS_ARE_CONTEXT,
    USES_USER_LABELS,
    NATURAL_CONVERSATION,
    THINKING_PARTNER,
    STAYS_ON_THE_TASK,
    DOES_NOT_RELITIGATE_INPUTS,
    DOES_NOT_RE_ASK,
    EXPLAINS_PURPOSE,
    LISTENS_FIRST,
)
UNIVERSAL_RULES: frozenset[tuple[str, str]] = frozenset(DEFAULT_RULES)
