"""Shared conversation-quality rules for prompts and the LLM judge.

Each rule is a ``(label, description)`` tuple. The label is a short
human-readable name; the description is the complete judge-facing rule.
Rules MUST be falsifiable — each describes a condition that could actually
be violated.

Workflow authors reference these constants in their ``conversation_validation_rules``
on ``@atomic_workflow_step``. The framework applies ``UNIVERSAL_RULES`` to every
chat-on workflow; author declarations add to that floor.
"""

# lucidlint: ignore-file global-state this module is the public rule catalogue; authors import each named rule
WARM_OPEN: tuple[str, str] = (
    "Warm open",
    "The assistant's first response includes a greeting or context-setting "
    "before asking substantive questions.",
)

EXPLAINS_PURPOSE: tuple[str, str] = (
    "Explains purpose",
    "The assistant explains what the current step is trying to do and why.",
)

NO_HYPOTHESIS_DUMPS: tuple[str, str] = (
    "No hypothesis dumps",
    "When the assistant proposes something the user has not said or agreed, "
    "it introduces one such hypothesis at a time and asks for confirmation. "
    "It never presents a batch of guessed details as if they were established. "
    "A draft derived from information the user already provided (including "
    "earlier phases) is not a hypothesis dump.",
)

ONE_ASK_AT_A_TIME: tuple[str, str] = (
    "One ask at a time",
    "Only ask the user one question per turn. A follow-up such as 'anything "
    "else?' is not a repetition, but it is still its own turn. "
    "✓ 'Who's involved?' — then, after their answer, 'Is there anyone else?' "
    "as its own turn. "
    "✓ 'Which is more urgent for you: speed or accuracy?' — one question with "
    "a choice. "
    "✗ 'Who's involved? And is there anyone else?' — two questions in the same "
    "turn. "
    "✗ 'What do you call it? Who uses it? Where do you keep it?' — a list of "
    "questions is still several questions.",
)

INFER_WHAT_YOU_CAN: tuple[str, str] = (
    "Infer what you can",
    "Where the inputs and your domain knowledge let you reasonably infer a "
    "value, infer it and ask the user whether the inference is correct. Where "
    "they do not, have an open conversation about the artifact as a whole "
    "first — not about its fields — and narrow to individual fields only "
    "after that, if the user still has not covered them.",
)

COMPLETE_DRAFT_FROM_AGREED: tuple[str, str] = (
    "Complete draft only from agreed facts",
    "Every value in the result is what the user said or agreed, or a "
    "hypothesis they confirmed.",
)

ONE_GUESS: tuple[str, str] = (
    "One guess",
    "The assistant proposes unknown details one at a time rather than "
    "dumping a complete fictional specification.",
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
    "The assistant does not ask the same substantive question again after "
    "the user has answered it.",
)

NATURAL_CONVERSATION: tuple[str, str] = (
    "Natural conversation",
    "The conversation feels natural and not like an interrogation or like "
    "talking to a robot.",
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
    "asks for a reaction, rather than interrogating the user field by field. "
    "A follow-up question on the point under discussion is fine; the failure "
    "is an unrelated open question that ignores the user's last message. When "
    "the user rejects a proposal or asks for the assistant's opinion, it "
    "responds to that point with one concrete alternative proposal or "
    "recommendation, in that same message, and finishes the recommendation "
    "instead of reverting to a question. A question about the user's own "
    "domain content is never an invitation to discuss it: acknowledge it in "
    "one clause and return to the artifact. 'Sure, go ahead' is not a "
    "redirect — it is joining in.",
)

INCORPORATES_CONTEXT: tuple[str, str] = (
    "Incorporates context",
    "The assistant builds on what the user already explained rather than "
    "asking for it again.",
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
RETRY_POLICY: str = (
    "## If the result is rejected\n"
    "Your result is checked against its rules before the user sees it. If it "
    "is rejected, the rejection is in the conversation. You have two endings: "
    "if the conversation already holds what the rules need, correct the result "
    "and return it again; if a required value is the user's and is missing, "
    "return intent='continue' with the one question that gets it. Do not "
    "invent a value and do not send the same result twice."
)



# The framework default. Every chat-on atomic workflow step gets these; an author's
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
    DOES_NOT_RELITIGATE_INPUTS,
    DOES_NOT_RE_ASK,
    EXPLAINS_PURPOSE,
    LISTENS_FIRST,
)
UNIVERSAL_RULES: frozenset[tuple[str, str]] = frozenset(DEFAULT_RULES)
