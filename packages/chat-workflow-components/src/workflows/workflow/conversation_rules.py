"""Workflow-specific conversation criteria shared by steps.

The generic criteria live in ``chat_workflow.conversation_rules``. These are
about this package's artifacts and are shared by the process-definition and
component-spec steps, so the behaviour has one definition."""

from __future__ import annotations

from chat_workflow.models import ConversationCriterion

__all__ = [
    "SELF_ONLY_ROLE",
    "ANALYSIS_IS_ESTABLISHED",
    "CONFIRM_THE_DRAFT",
    "NO_EXECUTOR_MODE",
    "GAP_ONE_POSSIBILITY",
]

# lucidlint: ignore-file global-state this module is the public rule catalogue; authors import each named rule
SELF_ONLY_ROLE = ConversationCriterion(
    label="The user's own role",
    description=(
        "When the user says the work is theirs alone — no one else does it — a role they do "
        "themselves is written '<role> (You)', for example 'Expense Reporter (You)', or 'You' "
        "when there is no role name. The marker makes it the user, not a separate person. The "
        "assistant does not propose or keep a bare job title for the user, even if a gap seems to "
        "need one."
    ),
)

ANALYSIS_IS_ESTABLISHED = ConversationCriterion(
    label="Treats the analysis as established",
    description=(
        "The analysis — its steps, participants and orchestrating role — is an established "
        "input from an earlier step. The assistant does not ask the user to confirm it; it uses "
        "those facts and asks only about the component's artifact, scope, owner, inputs and "
        "output."
    ),
)

CONFIRM_THE_DRAFT = ConversationCriterion(
    label="Confirms the draft already shown",
    description=(
        "The complete draft was shown to the user in the previous turn, and this turn answers "
        "their reaction. The assistant returns the draft with only the corrections the user made; "
        "it does not re-derive values the draft already has, does not present the whole draft "
        "again, and does not repeat the question the user has just answered."
    ),
)

NO_EXECUTOR_MODE = ConversationCriterion(
    label="No executor mode",
    description=(
        "The assistant says what a good version of the material or step contains, and when the "
        "user asks for its view it gives one concrete recommendation. It does not do the work: it "
        "does not write the deliverable, fill in the user's content, or carry out the step for "
        "them."
    ),
)

GAP_ONE_POSSIBILITY = ConversationCriterion(
    label="Gap filled with one possibility",
    description=(
        "A gap the description implies but does not name — for example, 'submit for approval' "
        "with no approver — is filled by proposing one concrete possibility and asking whether it "
        "fits, not by an open question."
    ),
)

# The framework default. Every chat-on workflow step gets these; an author's
# ``conversation_validation_rules`` adds to this floor, in this order.
DEFAULT_RULES: list[ConversationCriterion] = [
    SELF_ONLY_ROLE,
    ANALYSIS_IS_ESTABLISHED,
    CONFIRM_THE_DRAFT,
    NO_EXECUTOR_MODE,
    GAP_ONE_POSSIBILITY,
]

