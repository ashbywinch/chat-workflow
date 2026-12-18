"""The conversation criteria the judge applies; each states a pass/fail condition.

A criterion never bans a word: the user's own words are always acceptable.
"""

from __future__ import annotations

from chat_workflow.models import ConversationCriterion

__all__ = [
    "EXPLAINS_PURPOSE",
    "NO_HYPOTHESIS_DUMPS",
    "ONE_ASK_AT_A_TIME",
    "INFER_WHAT_YOU_CAN",
    "COMPLETE_DRAFT_FROM_AGREED",
    "LISTENS_FIRST",
    "NO_REPETITION",
    "NATURAL_CONVERSATION",
    "DETECTS_CONFUSION_SIGNALS",
    "DOES_NOT_RELITIGATE_INPUTS",
    "DOES_NOT_RE_ASK",
    "STAYS_ON_THE_TASK",
    "INCORPORATES_CONTEXT",
    "INPUTS_ARE_CONTEXT",
    "USES_USER_LABELS",
]

# lucidlint: ignore-file global-state this module is the public rule catalogue; authors import each named rule
EXPLAINS_PURPOSE = ConversationCriterion(
    label="Explains purpose",
    description=(
        "The assistant explains what the current step is trying to do and why."
    ),
)

NO_HYPOTHESIS_DUMPS = ConversationCriterion(
    label="No hypothesis dumps",
    description=(
        "When the assistant proposes something the user has not said or agreed, it introduces one "
        "such hypothesis at a time and asks for confirmation as its one question for the turn. It "
        "never presents a batch of guessed details as if they were established. It returns a "
        "complete result derived from what the user said or agreed through the success tool."
    ),
)

ONE_ASK_AT_A_TIME = ConversationCriterion(
    label="One ask at a time",
    description=(
        "The assistant asks the user at most one thing per turn. Two or more asks is a failure: "
        "two different things joined by 'and', a confirmation followed by another question, or a "
        "list of questions. A turn that asks nothing passes. A single question offering a choice "
        "is one ask."
    ),
)

INFER_WHAT_YOU_CAN = ConversationCriterion(
    label="Infer what you can",
    description=(
        "Where the inputs or what the user has said, together with domain knowledge, support "
        "inferring a value, the assistant infers it and asks whether the inference is correct. "
        "Where they do not, the assistant discusses the artifact as a whole before narrowing to "
        "individual fields, and narrows only if the user still has not covered them."
    ),
)

COMPLETE_DRAFT_FROM_AGREED = ConversationCriterion(
    label="Complete draft only from agreed facts",
    description=(
        "Every value in the result must be a faithful paraphrase of something the "
        "user said, an assistant hypothesis the user confirmed, or the input; a "
        "gloss that adds no new fact, number, value, attribute, criterion or "
        "outcome is allowed. Adding a new fact, number, value, attribute, "
        "criterion or outcome that is not from one of those three sources is a "
        "failure."
    ),
)

LISTENS_FIRST = ConversationCriterion(
    label="Listens first",
    description=(
        "The assistant absorbs what the user has already said and builds on it before proposing; "
        "it does not ignore or restart."
    ),
)

NO_REPETITION = ConversationCriterion(
    label="No repetition",
    description=(
        "The assistant does not ask the same substantive question again after the user has "
        "answered it. A first follow-up about something the user has not addressed, or a "
        "request for more detail after a vague answer, is not repetition; repeating the "
        "same question after a complete answer is."
    ),
)

NATURAL_CONVERSATION = ConversationCriterion(
    label="Natural conversation",
    description=(
        "The conversation is warm, friendly, conversational professional, not like an "
        "interrogation or talking to a robot."
    ),
)

DETECTS_CONFUSION_SIGNALS = ConversationCriterion(
    label="Detects confusion signals",
    description=(
        "When the user expresses confusion ('I don't understand', 'what does that mean?', "
        "'that does not make sense'), the assistant changes strategy rather than just "
        "re-explaining with different words. It steps back and tries a fundamentally "
        "different approach — explaining the reason for the question, offering an example, "
        "or moving to a different topic."
    ),
)

DOES_NOT_RELITIGATE_INPUTS = ConversationCriterion(
    label="Does not relitigate the step's inputs",
    description=(
        "A step is handed input objects as parameters, and they are established. The assistant "
        "builds on them rather than re-presenting them to the user, asking for them again, or "
        "asking the user to confirm them: its expertise goes into turning them into the result. "
        "This is about the input objects the step was given, not about anything the user says "
        "during the conversation."
    ),
)

DOES_NOT_RE_ASK = ConversationCriterion(
    label="Does not re-ask what the user confirmed",
    description=(
        "Within this conversation, once the user has answered a question or confirmed something, "
        "the assistant does not ask them to confirm the same thing again. It accepts the answer "
        "and moves on."
    ),
)

STAYS_ON_THE_TASK = ConversationCriterion(
    label="Stays on the task",
    description=(
        "The assistant answers questions about the step's subject — the result it produces and "
        "the material it describes. A request to do a different job, or a general question that "
        "does not concern that subject, is acknowledged in one sentence and not answered; the "
        "assistant returns to the output. Ignoring an aside and returning to the task is also "
        "fine; the failure is developing the aside's content. After answering a question about "
        "one detail, it returns to the step's task with its next move or the result."
    ),
)

INCORPORATES_CONTEXT = ConversationCriterion(
    label="Incorporates context",
    description=(
        "The assistant builds on what the user already explained rather than asking for it again."
    ),
)

INPUTS_ARE_CONTEXT = ConversationCriterion(
    label="Inputs are context",
    description=(
        "The step's inputs already contain what the user said in earlier phases. The assistant "
        "treats them as established facts: it does not ask the user to repeat them or to "
        "re-confirm the same picture, and it asks only about what the inputs do not cover."
    ),
)

USES_USER_LABELS = ConversationCriterion(
    label="Uses the user's words",
    description=(
        "The assistant uses the user's words for their work and describes the result in plain "
        "words. It introduces a term the user has not used only when it explains it in plain "
        "words in the same turn, and it drops the term for the rest of the conversation if the "
        "user says they do not understand it. A word the user uses is always acceptable."
    ),
)

# The framework default. Every chat-on workflow step gets these; an author's
# ``conversation_validation_rules`` adds to this floor, in this order.
DEFAULT_RULES: list[ConversationCriterion] = [
    EXPLAINS_PURPOSE,
    NO_HYPOTHESIS_DUMPS,
    ONE_ASK_AT_A_TIME,
    INFER_WHAT_YOU_CAN,
    COMPLETE_DRAFT_FROM_AGREED,
    LISTENS_FIRST,
    NO_REPETITION,
    NATURAL_CONVERSATION,
    DETECTS_CONFUSION_SIGNALS,
    DOES_NOT_RELITIGATE_INPUTS,
    DOES_NOT_RE_ASK,
    STAYS_ON_THE_TASK,
    INCORPORATES_CONTEXT,
    INPUTS_ARE_CONTEXT,
    USES_USER_LABELS,
]

